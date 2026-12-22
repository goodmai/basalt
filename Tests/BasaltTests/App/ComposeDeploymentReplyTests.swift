@testable import BasaltAppCore
import BasaltCore
import Foundation
import Testing

@Suite("Compose publication HTTP and receipt contract")
struct ComposeDeploymentReplyTests {
    private let state = ComposeBlockBuilderState(mode: .pro)
    private let endpoint = EngineEndpoint.loopback(port: 8181, token: "admin")

    private func target() throws -> ComposeReviewTarget {
        let session = LocalStudioScope(base: endpoint.base, epoch: 5, account: "account")
        return try #require(ComposeReviewTarget(state: state, session: session, epoch: 5))
    }

    private func restoration(
        _ flow: inout ComposeReviewFlow, _ owner: ComposeReviewTarget
    ) throws -> ComposeReviewFlow.Ticket {
        flow.discover(owner)
        let discovery = try #require(flow.pending(for: owner))
        let ready = ComposeBlockAPI.Preview(ComposeDiff(), operation: .rollback, token: UUID().uuidString, canRollback: true)
        _ = flow.finish(.live(ready), for: discovery, current: owner, state: state)
        flow.execute(.rollback, offered: discovery, current: owner)
        return try #require(flow.pending(for: owner))
    }

    @Test("An internal error is identifiable only on the matching no-store endpoint")
    func transport() throws {
        let owner = try target()
        var flow = ComposeReviewFlow()
        let restore = try restoration(&flow, owner)
        let request = try ComposeYAMLClient.deploymentRequest(state, endpoint: endpoint, ticket: restore)
        let url = try #require(request.url)
        let fields = ["Content-Type": "application/json"]
        let cases: [Int: ComposeReviewFailure] = [409: .changed, 503: .notRunning, 500: .unavailable]
        for (code, expected) in cases {
            let response = try #require(HTTPURLResponse(url: url, statusCode: code, httpVersion: nil, headerFields: fields))
            #expect(throws: expected) { _ = try ComposeYAMLClient.status(response, for: request) }
        }
        let headers = ["Content-Type": "application/json", "Cache-Control": "no-store"]
        let server = try #require(HTTPURLResponse(url: url, statusCode: 500, httpVersion: nil, headerFields: headers))
        let status = try ComposeYAMLClient.status(server, for: request)
        #expect(status == 500)
        let fallback = Data(#"{"code":500,"error":"Internal error"}"#.utf8)
        let response = ComposeYAMLClient.liveReply(fallback, status: status, ticket: restore)
        guard case .failure(.uncertain) = response else { Issue.record("Unexpected outcome"); return }
    }

    @Test("Known refusals never transform into successful results or automatic retries")
    func passthrough() {
        for failure: ComposeReviewFailure in [.source(.tooLarge), .degraded, .access, .notRunning, .refused] {
            let response = ComposeYAMLClient.transportFailure(failure, mutation: true)
            guard case .failure(let cause) = response else { Issue.record("Lost refusal"); continue }
            #expect(cause == failure)
        }
    }

    @Test("Discovery and execution cannot be satisfied by an import or compile reply")
    func isolation() throws {
        let owner = try target()
        let yaml = state.compiledYAML
        let config = state.includesDistillation ? state.distillation : nil
        let document = try ComposeBlockDocument(yaml: yaml, name: state.pipelineName, graph: state.graph, distillation: config)
        let delta = ComposeYAMLDelta(before: "", after: yaml)
        var flow = ComposeReviewFlow()
        flow.discover(owner)
        let discovery = try #require(flow.pending(for: owner))
        let restore = try restoration(&flow, owner)
        for job in [discovery, restore] {
            #expect(!job.accepts(.checked(warnings: 0, source: yaml)))
            #expect(!job.accepts(.preview(document, delta)))
        }
        let taken = flow.take(restore, current: owner)
        try #require(taken)
        let mismatch = ComposeBlockAPI.Preview(ComposeDiff(), canRollback: true)
        _ = flow.finish(.live(mismatch), for: restore, current: owner, state: state)
        guard case .failure(.uncertain)? = flow.visible(for: owner)?.1 else { Issue.record("Wrong receipt"); return }
    }

    @Test("An apply preview cannot be replaced with a restore operation")
    func crossOperation() throws {
        var flow = ComposeReviewFlow()
        let owner = try target()
        flow.begin(owner)
        let check = try #require(flow.pending(for: owner))
        let checked = ComposeReviewReply.checked(warnings: 0, source: state.compiledYAML)
        _ = flow.finish(checked, for: check, current: owner, state: state)
        flow.preview(check, current: owner)
        let job = try #require(flow.pending(for: owner))
        let wrong = ComposeBlockAPI.Preview(ComposeDiff(), operation: .rollback, token: UUID().uuidString, canRollback: true)
        _ = flow.finish(.live(wrong), for: job, current: owner, state: state)
        guard case .failure(.incompatible)? = flow.visible(for: owner)?.1 else { Issue.record("Wrong offer"); return }
    }

    @Test("Unchanged and restart-required views cannot authorize a restore", arguments: [false, true])
    func previous(available: Bool) throws {
        let owner = try target()
        var restart = ComposeDiff()
        restart.restart = "needs restart"
        let same = ComposeBlockAPI.Preview(ComposeDiff(), canRollback: available, unchanged: true)
        for result in [same, ComposeBlockAPI.Preview(restart, canRollback: available)] {
            var flow = ComposeReviewFlow()
            flow.discover(owner)
            let ticket = try #require(flow.pending(for: owner))
            _ = flow.finish(.live(result), for: ticket, current: owner, state: state)
            guard case .live(let saved)? = flow.visible(for: owner)?.1 else { Issue.record("Lost status"); continue }
            #expect(saved.canRollback == available)
            #expect(saved.status == result.status)
            flow.execute(.rollback, offered: ticket, current: owner)
            #expect(flow.pending(for: owner) == nil)
        }
    }
}

extension ComposeDeploymentReplyTests {
    @Test("A single text binding handles successive IME writes but cannot overwrite an external revision")
    func editing() throws {
        var current = state
        _ = ComposeBlockBuilderReducer.reduce(&current, .editYAML(""))
        var sequence = ComposeEditSequence()
        let shown = current.mutationGeneration
        for input in ["n", "ni", "你", "你好", "你好🧱"] {
            try #require(sequence.accepts(shown, current: current.mutationGeneration))
            _ = ComposeBlockBuilderReducer.reduce(&current, .editYAML(input))
            sequence.record(shown, committed: current.mutationGeneration)
            #expect(sequence.accepts(shown, current: current.mutationGeneration))
            #expect(current.yamlDraft == input)
        }
        let previous = current.mutationGeneration
        let reset = current.compiledYAML
        _ = ComposeBlockBuilderReducer.reduce(&current, .editYAML(reset))
        let replacement = current.mutationGeneration
        #expect(!sequence.accepts(shown, current: replacement))
        #expect(!sequence.accepts(previous, current: replacement))
        #expect(sequence.accepts(replacement, current: replacement))
        _ = ComposeBlockBuilderReducer.reduce(&current, .editYAML("reopened"))
        sequence.record(replacement, committed: current.mutationGeneration)
        #expect(!sequence.accepts(shown, current: current.mutationGeneration))
        #expect(!sequence.accepts(previous, current: current.mutationGeneration))
    }
}

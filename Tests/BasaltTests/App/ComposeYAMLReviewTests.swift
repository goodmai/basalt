@testable import BasaltAppCore
import BasaltCore
import Foundation
import Testing

@Suite("Compose source, revision and session")
struct ComposeYAMLReviewTests {
    private func target(_ state: ComposeBlockBuilderState, account: String = "alice") throws -> ComposeReviewTarget {
        let session = LocalStudioScope(base: EngineEndpoint.loopback(port: 8181, token: nil).base, epoch: 8, account: account)
        return try #require(ComposeReviewTarget(state: state, session: session, epoch: 8))
    }

    private func draft(_ state: inout ComposeBlockBuilderState) throws -> ComposeReviewReply {
        let blocks = ComposeBlockAPI.Blocks(name: "edited", graph: .starterTemplate, distillation: nil)
        let yaml = try blocks.graph.compileComposeV3YAML(name: blocks.name)
        _ = ComposeBlockBuilderReducer.reduce(&state, .editYAML(yaml))
        return ComposeYAMLClient.decode(try JSONEncoder().encode(blocks), status: 200, state: state)
    }

    @Test func onlyASecondMatchingImportCanReplaceTheGraph() throws {
        var state = ComposeBlockBuilderState(mode: .pro)
        let original = state.compiledYAML
        let result = try draft(&state)
        let owner = try target(state)
        var flow = ComposeReviewFlow()
        flow.begin(owner)
        let first = try #require(flow.pending(for: owner))
        let action = flow.finish(result, for: first, current: owner, state: state)
        #expect(action == nil && state.compiledYAML == original)
        flow.preview(first, current: owner)
        #expect(flow.pending(for: owner) == nil)
        flow.confirm(first, current: owner)
        let second = try #require(flow.pending(for: owner))
        #expect(second != first && second.liveSource == nil)
        let old = flow.finish(result, for: first, current: owner, state: state)
        #expect(old == nil)
        let receipt = flow.finish(result, for: second, current: owner, state: state)
        let applied = try #require(receipt)
        let source = state.yamlDraft
        let effects = ComposeBlockBuilderReducer.reduce(&state, applied)
        #expect(effects.isEmpty && !state.isEditingYAML && state.yamlDraft == nil)
        #expect(state.pipelineName == "edited" && state.compiledYAML == source && !state.includesDistillation)
        #expect(flow.visible(for: owner) == nil)
    }

    @Test func replacementMustStillDescribeTheSameBlocks() throws {
        var state = ComposeBlockBuilderState(mode: .pro)
        let result = try draft(&state)
        guard case .preview(let document, let delta) = result else { Issue.record("Missing preview"); return }
        let owner = try target(state)
        var flow = ComposeReviewFlow()
        flow.begin(owner)
        let first = try #require(flow.pending(for: owner))
        _ = flow.finish(result, for: first, current: owner, state: state)
        flow.confirm(first, current: owner)
        let second = try #require(flow.pending(for: owner))
        var graph = document.graph
        graph.nodes[0].x += 1
        let different = try ComposeBlockDocument(yaml: document.yaml, name: document.name, graph: graph, distillation: nil)
        let action = flow.finish(.preview(different, delta), for: second, current: owner, state: state)
        #expect(action == nil && state.isEditingYAML)
        guard case .failure(.incompatible)? = flow.visible(for: owner)?.1 else { Issue.record("Changed graph accepted"); return }
    }

    @Test func closingOrRevertingUnchangedSourceDoesNotLeaveAStaleDraft() throws {
        for exit in [ComposeBlockBuilderAction.leaveYAML, .setMode(.advanced)] {
            var state = ComposeBlockBuilderState(mode: .pro)
            _ = ComposeBlockBuilderReducer.reduce(&state, .loadStarterTemplate)
            let original = state.compiledYAML
            try #require(!original.isEmpty)
            _ = ComposeBlockBuilderReducer.reduce(&state, .editYAML(original + "\n"))
            _ = ComposeBlockBuilderReducer.reduce(&state, .editYAML(original))
            _ = ComposeBlockBuilderReducer.reduce(&state, exit)
            #expect(state.yamlDraft == nil && !state.isEditingYAML)
            _ = ComposeBlockBuilderReducer.reduce(&state, .setMode(.pro))
            _ = ComposeBlockBuilderReducer.reduce(&state, .setPipelineName("updated"))
            #expect(state.yamlDraft == nil && state.compiledYAML != original)
            let edited = state.compiledYAML + "\n"
            _ = ComposeBlockBuilderReducer.reduce(&state, .editYAML(edited))
            _ = ComposeBlockBuilderReducer.reduce(&state, exit)
            #expect(state.yamlDraft == edited && !state.isEditingYAML)
        }
    }

    @Test func editCancelRetryAndModeRoundTripRetainSourceButExpireConfirmation() throws {
        var state = ComposeBlockBuilderState(mode: .pro)
        let result = try draft(&state)
        let source = try #require(state.yamlDraft)
        let owner = try target(state)
        let other = try target(state, account: "bob")
        var flow = ComposeReviewFlow()
        flow.begin(owner)
        let first = try #require(flow.pending(for: owner))
        flow.begin(nil)
        flow.begin(owner)
        let retry = try #require(flow.pending(for: owner))
        let cancelled = flow.finish(result, for: first, current: owner, state: state)
        #expect(cancelled == nil && flow.pending(for: owner) == retry)
        _ = flow.finish(result, for: retry, current: owner, state: state)
        flow.confirm(retry, current: other)
        #expect(flow.visible(for: other) == nil && flow.pending(for: owner) == nil)
        flow.confirm(retry, current: owner)
        let final = try #require(flow.pending(for: owner))
        let wrongAccount = flow.finish(result, for: final, current: other, state: state)
        #expect(wrongAccount == nil)
        for action in [ComposeBlockBuilderAction.leaveYAML, .setMode(.advanced), .setMode(.pro)] {
            _ = ComposeBlockBuilderReducer.reduce(&state, action)
            #expect(!state.isEditingYAML && state.yamlDraft == source)
        }
        _ = ComposeBlockBuilderReducer.reduce(&state, .editYAML(source))
        let current = try target(state)
        #expect(current != owner)
        let old = flow.finish(result, for: final, current: current, state: state)
        #expect(old == nil && state.isEditingYAML && state.yamlDraft == source)
        #expect(ComposeReviewTarget(state: state, session: owner.session, epoch: 9) == nil)
        #expect(ComposeReviewTarget(state: state, session: nil, epoch: 8) == nil)
    }

    @Test func failedImportNeverChangesBlocksOrTriggersEffects() throws {
        var state = ComposeBlockBuilderState(mode: .pro)
        let original = state.compiledYAML
        let text = "a: 1\na: 2\n"
        _ = ComposeBlockBuilderReducer.reduce(&state, .editYAML(text))
        let owner = try target(state)
        var flow = ComposeReviewFlow()
        flow.begin(owner)
        let job = try #require(flow.pending(for: owner))
        let body = try JSONEncoder().encode(ComposeBlockAPI.Rejection(.duplicateKey(line: 2)))
        let reply = ComposeYAMLClient.decode(body, status: 400, state: state)
        let action = flow.finish(reply, for: job, current: owner, state: state)
        _ = ComposeBlockBuilderReducer.reduce(&state, try #require(action))
        #expect(state.yamlImportError == .duplicateKey(line: 2))
        for blocked in [ComposeBlockBuilderAction.validateGraph, .compileYAML, .requestExportRawYAML,
                        .requestColabSync, .requestPromoteToSimple(presetID: "test", displayName: "Test")] {
            let effects = ComposeBlockBuilderReducer.reduce(&state, blocked)
            #expect(effects.isEmpty && state.lastStatusKey == nil)
        }
        #expect(state.yamlDraft == text && state.compiledYAML == original && state.isEditingYAML)
    }

    @Test func pendingApprovalCannotCrossAnEditOrAModeChange() throws {
        var state = ComposeBlockBuilderState(mode: .pro)
        let result = try draft(&state)
        let baseline = state
        let owner = try target(state)
        var flow = ComposeReviewFlow()
        flow.begin(owner)
        let first = try #require(flow.pending(for: owner))
        _ = flow.finish(result, for: first, current: owner, state: state)
        flow.confirm(first, current: owner)
        let pending = try #require(flow.pending(for: owner))
        for blocked in [ComposeBlockBuilderAction.removeNode(id: "primary_llm"), .loadStarterTemplate,
                        .setPipelineName("stale"), .updateTemperature(2.5)] {
            let effects = ComposeBlockBuilderReducer.reduce(&state, blocked)
            #expect(effects.isEmpty && state.graph == baseline.graph && state.pipelineName == baseline.pipelineName)
            #expect(state.isEditingYAML && state.yamlDraft == baseline.yamlDraft && state.distillation == baseline.distillation)
        }
        let edited = try target(state)
        #expect(edited != owner)
        let stale = flow.finish(result, for: pending, current: edited, state: state)
        #expect(stale == nil)
        _ = ComposeBlockBuilderReducer.reduce(&state, .setMode(.advanced))
        #expect(!state.isEditingYAML && state.yamlDraft == baseline.yamlDraft && state.reviewSource == baseline.compiledYAML)
        _ = ComposeBlockBuilderReducer.reduce(&state, .setMode(.pro))
        let source = try #require(state.yamlDraft)
        _ = ComposeBlockBuilderReducer.reduce(&state, .editYAML(source))
        let resumed = try target(state)
        #expect(resumed != edited && flow.pending(for: resumed) == nil)
    }

    @Test func changingAConnectionChangesTheDerivedOrder() throws {
        let graph = ComposeBlockGraph(nodes: ["a", "z"].map {
            ComposeBlockNode(id: $0, kind: .model, label: $0, modelOrRef: "org/" + $0)
        })
        var state = ComposeBlockBuilderState(mode: .pro, graph: graph)
        #expect(state.linkAction(from: "z", to: "a") == nil)
        _ = ComposeBlockBuilderReducer.reduce(&state, .selectNode("z"))
        let add = try #require(state.linkAction(from: "z", to: "a"))
        _ = ComposeBlockBuilderReducer.reduce(&state, add)
        #expect(state.validationReport.orderedNodeIDs == ["z", "a"])
        var ambiguous = state
        ambiguous.graph.edges.append(ComposeBlockEdge(id: "copy", from: "z", to: "a"))
        #expect(ambiguous.linkAction(from: "z", to: "a") == nil)
        let remove = try #require(state.linkAction(from: "z", to: "a"))
        _ = ComposeBlockBuilderReducer.reduce(&state, remove)
        #expect(state.validationReport.orderedNodeIDs == ["a", "z"] && state.graph.edges.isEmpty)
        _ = ComposeBlockBuilderReducer.reduce(&state, .editYAML("draft"))
        #expect(state.linkAction(from: "z", to: "a") == nil)
    }

    @Test func changedRangeAndMirroredCommandAreByteSensitive() throws {
        let old = "prefix\ne\u{301}\nend\n"
        let new = "prefix\né\nend\n"
        let delta = ComposeYAMLDelta(before: old, after: new)
        #expect(delta.firstLine == 2 && delta.changed)
        #expect(delta.removed.utf8.elementsEqual("- e\u{301}".utf8))
        #expect(delta.added.utf8.elementsEqual("+ é".utf8))
        #expect(!ComposeYAMLDelta(before: old, after: old).changed)
        let command = try #require(ComposeReviewCLI.mirror(path: "a'b.yaml", source: new))
        #expect(command.contains(CanonicalManifestDigest.sha256Hex(of: Data(new.utf8))))
        #expect(command.hasSuffix("basalt compose config --file " + ProShellQuoter.singleQuote("./a'b.yaml")))
        #expect(ComposeReviewCLI.mirror(path: "file\nanother", source: new) == nil)
    }
}

@Suite("Compose REST contract")
struct ComposeYAMLClientTests {
    private let local = EngineEndpoint.loopback(port: 8181, token: "admin")

    private func checked(_ state: ComposeBlockBuilderState) throws -> ComposeReviewReply {
        let report = state.validationReport
        let result = ComposeBlockAPI.Compilation(
            yaml: state.compiledYAML, topologicalOrder: report.orderedNodeIDs, warnings: report.warnings.map { "\($0)" }
        )
        return ComposeYAMLClient.decode(try JSONEncoder().encode(result), status: 200, state: state)
    }

    @Test func localAuthenticatedRequestsSendOnlyTheChosenRepresentation() throws {
        var state = ComposeBlockBuilderState(mode: .pro)
        state.distillation.colab.remoteStatus.lastError = "private detail"
        let request = try ComposeYAMLClient.request(state, endpoint: local)
        #expect(request.url == local.base.appending(path: "admin/api/compose/blocks/compile"))
        #expect(request.httpMethod == "POST")
        #expect(request.value(forHTTPHeaderField: "Authorization") == "Bearer admin")
        #expect(request.value(forHTTPHeaderField: "Cache-Control") == "no-store")
        let blocks = try JSONDecoder().decode(ComposeBlockAPI.Blocks.self, from: #require(request.httpBody))
        #expect(blocks.graph == state.graph && blocks.name == state.pipelineName)
        #expect(blocks.distillation?.colab.remoteStatus.lastError == nil)
        let source = "name: edited\n"
        _ = ComposeBlockBuilderReducer.reduce(&state, .editYAML(source))
        let edit = try ComposeYAMLClient.request(state, endpoint: local)
        #expect(edit.url == local.base.appending(path: "admin/api/compose/blocks/import"))
        let payload = try #require(edit.httpBody)
        #expect(OrderedJSON.decodeExact(ComposeBlockAPI.Source.self, from: payload)?.yaml == source)
        #expect(throws: ComposeReviewFailure.changed) {
            _ = try ComposeYAMLClient.request(state, endpoint: local, liveSource: source)
        }
        var external = URLComponents()
        external.scheme = "http"
        external.host = "example.invalid"
        external.port = 8181
        let remote = EngineEndpoint(base: try #require(external.url), token: "admin")
        for denied in [remote, EngineEndpoint.loopback(port: 8181, token: nil), .loopback(port: 8181, token: "a b")] {
            #expect(throws: ComposeReviewFailure.access) { _ = try ComposeYAMLClient.request(state, endpoint: denied) }
        }
        _ = ComposeBlockBuilderReducer.reduce(&state, .editYAML(String(repeating: "\n", count: 160_000)))
        #expect(throws: ComposeReviewFailure.source(.tooLarge)) { _ = try ComposeYAMLClient.request(state, endpoint: local) }
        for mode in [UIExperienceMode.simple, .labs] {
            _ = ComposeBlockBuilderReducer.reduce(&state, .setMode(mode))
            #expect(throws: ComposeReviewFailure.access) { _ = try ComposeYAMLClient.request(state, endpoint: local) }
        }
    }

    @Test func staleMismatchedOrUnexpectedDocumentsFailClosed() throws {
        var state = ComposeBlockBuilderState(mode: .pro)
        let wrong = ComposeBlockAPI.Compilation(yaml: state.compiledYAML, topologicalOrder: [], warnings: [])
        let invalid = try JSONEncoder().encode(wrong)
        guard case .failure(.incompatible) = ComposeYAMLClient.decode(invalid, status: 200, state: state) else {
            Issue.record("Wrong topological order accepted")
            return
        }
        let blocks = ComposeBlockAPI.Blocks(name: "edited", graph: .starterTemplate, distillation: nil)
        let source = try blocks.graph.compileComposeV3YAML(name: blocks.name)
        let valid = try JSONEncoder().encode(blocks)
        _ = ComposeBlockBuilderReducer.reduce(&state, .editYAML(source + "\n"))
        guard case .failure(.incompatible) = ComposeYAMLClient.decode(valid, status: 200, state: state) else {
            Issue.record("Source bytes changed")
            return
        }
        _ = ComposeBlockBuilderReducer.reduce(&state, .editYAML(source))
        for key in ["name", "extra"] {
            var corrupt = Data("{\"\(key)\":\"edited\",".utf8)
            corrupt.append(contentsOf: valid.dropFirst())
            guard case .failure(.incompatible) = ComposeYAMLClient.decode(corrupt, status: 200, state: state) else {
                Issue.record("Unexpected JSON key accepted")
                return
            }
        }
    }

    @Test func runningPreviewNeedsExplicitChoiceAndSameCheckedRevision() throws {
        var state = ComposeBlockBuilderState(mode: .advanced)
        let scope = try #require(LocalStudioClient(endpoint: local, epoch: 1)?.scope)
        let target = try #require(ComposeReviewTarget(state: state, session: scope, epoch: 1))
        var flow = ComposeReviewFlow()
        flow.begin(target)
        let first = try #require(flow.pending(for: target))
        flow.preview(first, current: target)
        #expect(flow.pending(for: target)?.liveSource == nil)
        let action = flow.finish(try checked(state), for: first, current: target, state: state)
        #expect(action == nil && flow.pending(for: target) == nil)
        flow.preview(first, current: target)
        let preview = try #require(flow.pending(for: target))
        let source = try #require(preview.liveSource)
        let request = try ComposeYAMLClient.request(state, endpoint: local, liveSource: source)
        #expect(request.url == local.base.appending(path: "admin/api/compose/blocks/preview"))
        let payload = try #require(request.httpBody)
        #expect(OrderedJSON.decodeExact(ComposeBlockAPI.Source.self, from: payload)?.yaml == state.compiledYAML)
        _ = ComposeBlockBuilderReducer.reduce(&state, .setPipelineName("new-name"))
        #expect(throws: ComposeReviewFailure.changed) {
            _ = try ComposeYAMLClient.request(state, endpoint: local, liveSource: source)
        }
        let updated = try #require(ComposeReviewTarget(state: state, session: scope, epoch: 1))
        #expect(flow.pending(for: updated) == nil)
        let late = flow.finish(.live(ComposeBlockAPI.Preview(ComposeDiff())), for: preview, current: updated, state: state)
        #expect(late == nil && flow.visible(for: updated) == nil)
    }

    @Test(arguments: ["ready", "restart", "refused"])
    func previewCarriesOnlyCountsAndOutcome(status: String) throws {
        let state = ComposeBlockBuilderState(mode: .advanced)
        var diff = ComposeDiff()
        diff.added = ["sensitive-name"]
        diff.chat = "sensitive-name"
        if status == "restart" { diff.restart = "reason" }
        if status == "refused" { diff.refusal = "reason" }
        let data = try JSONEncoder().encode(ComposeBlockAPI.Preview(diff))
        #expect(!String(decoding: data, as: UTF8.self).contains("sensitive-name"))
        let response = ComposeYAMLClient.decode(data, status: 200, state: state, live: true)
        guard case .live(let preview) = response else { Issue.record("Missing preview"); return }
        #expect(preview.status.rawValue == status && preview.added == 1 && preview.switchesChat)
        guard case .failure = ComposeYAMLClient.decode(data, status: 200, state: state) else {
            Issue.record("Live response accepted as a compilation")
            return
        }
    }

    @Test func previewStatusAndResponseBoundaries() throws {
        let state = ComposeBlockBuilderState()
        let request = try ComposeYAMLClient.request(state, endpoint: local, liveSource: state.compiledYAML)
        let url = try #require(request.url)
        let errors: [Int: ComposeReviewFailure] = [
            401: .access, 403: .access, 409: .changed, 413: .source(.tooLarge),
            422: .refused, 503: .notRunning, 404: .incompatible, 500: .unavailable
        ]
        for (code, failure) in errors {
            let response = try #require(HTTPURLResponse(url: url, statusCode: code, httpVersion: nil, headerFields: nil))
            #expect(throws: failure) { _ = try ComposeYAMLClient.status(response, for: request) }
        }
        let headers = ["Content-Type": "application/json", "Cache-Control": "no-store"]
        let valid = try #require(HTTPURLResponse(url: url, statusCode: 200, httpVersion: nil, headerFields: headers))
        let code = try ComposeYAMLClient.status(valid, for: request)
        #expect(code == 200)
        for target in [url.appending(path: "moved"), url] {
            let fields = target == url ? ["Content-Type": "application/json"] : headers
            let bad = try #require(HTTPURLResponse(url: target, statusCode: 200, httpVersion: nil, headerFields: fields))
            #expect(throws: ComposeReviewFailure.incompatible) { _ = try ComposeYAMLClient.status(bad, for: request) }
        }
    }
}

extension ComposeYAMLReviewTests {
    private func live(
        _ state: ComposeBlockBuilderState, _ flow: inout ComposeReviewFlow, token: String
    ) throws -> ComposeReviewFlow.Ticket {
        let owner = try target(state)
        flow.begin(owner)
        let check = try #require(flow.pending(for: owner))
        _ = flow.finish(.checked(warnings: 0, source: state.compiledYAML), for: check, current: owner, state: state)
        flow.preview(check, current: owner)
        let preview = try #require(flow.pending(for: owner))
        let ready = ComposeBlockAPI.Preview(ComposeDiff(), operation: .apply, token: token, canRollback: false)
        _ = flow.finish(.live(ready), for: preview, current: owner, state: state)
        return preview
    }

    @Test("Apply needs a fresh matching preview and a ticket has only one dispatch")
    func singleDispatch() throws {
        let state = ComposeBlockBuilderState(mode: .pro)
        let owner = try target(state)
        let token = UUID().uuidString
        var flow = ComposeReviewFlow()
        let preview = try live(state, &flow, token: token)
        flow.execute(.rollback, offered: preview, current: owner)
        #expect(flow.pending(for: owner) == nil)
        flow.execute(.apply, offered: preview, current: try target(state, account: "changed"))
        #expect(flow.pending(for: owner) == nil)
        flow.execute(.apply, offered: preview, current: owner)
        let apply = try #require(flow.pending(for: owner))
        let endpoint = EngineEndpoint.loopback(port: 8181, token: "admin")
        let request = try ComposeYAMLClient.deploymentRequest(state, endpoint: endpoint, ticket: apply)
        #expect(request.url == endpoint.base.appending(path: "admin/api/compose/blocks/apply"))
        #expect(request.timeoutInterval == 300)
        #expect(request.value(forHTTPHeaderField: "Cache-Control") == "no-store")
        let data = try #require(request.httpBody)
        let body = try JSONDecoder().decode(ComposeBlockAPI.Confirmation.self, from: data)
        #expect(body == .init(yaml: state.compiledYAML, token: token))
        let first = flow.take(apply, current: owner)
        let repeated = flow.take(apply, current: owner)
        #expect(first && !repeated)
        let interrupted = flow.detach()
        #expect(interrupted == owner)
        let reply = ComposeBlockAPI.Preview(ComposeDiff(), canRollback: true)
        _ = flow.finish(.live(reply), for: apply, current: owner, state: state)
        #expect(flow.visible(for: owner) == nil)
        flow.execute(.apply, offered: preview, current: owner)
        #expect(flow.pending(for: owner) == nil)
    }

    @Test("Rollback discovery works with broken draft text and never uploads that text")
    func restoreWithoutDraft() throws {
        var state = ComposeBlockBuilderState(mode: .pro)
        _ = ComposeBlockBuilderReducer.reduce(&state, .editYAML("[broken"))
        let owner = try target(state)
        let token = UUID().uuidString
        let endpoint = EngineEndpoint.loopback(port: 8181, token: "admin")
        var flow = ComposeReviewFlow()
        flow.discover(owner)
        let preview = try #require(flow.pending(for: owner))
        let check = try ComposeYAMLClient.deploymentRequest(state, endpoint: endpoint, ticket: preview)
        #expect(check.httpBody == Data("{}".utf8))
        #expect(check.timeoutInterval == 20)
        #expect(check.url == endpoint.base.appending(path: "admin/api/compose/blocks/rollback/preview"))
        let ready = ComposeBlockAPI.Preview(ComposeDiff(), operation: .rollback, token: token, canRollback: true)
        _ = flow.finish(.live(ready), for: preview, current: owner, state: state)
        flow.execute(.rollback, offered: preview, current: owner)
        let restore = try #require(flow.pending(for: owner))
        let request = try ComposeYAMLClient.deploymentRequest(state, endpoint: endpoint, ticket: restore)
        let body = try #require(request.httpBody)
        #expect(request.url == endpoint.base.appending(path: "admin/api/compose/blocks/rollback"))
        #expect(request.timeoutInterval == 300)
        #expect(try JSONDecoder().decode([String: String].self, from: body) == ["token": token])
        let first = flow.take(restore, current: owner)
        #expect(first)
        let result = ComposeBlockAPI.Preview(ComposeDiff(), canRollback: false)
        let data = try JSONEncoder().encode(result)
        let decoded = ComposeYAMLClient.liveReply(data, status: 200, ticket: restore)
        let action = flow.finish(decoded, for: restore, current: owner, state: state)
        #expect(action == nil)
        #expect(state.yamlDraft == "[broken")
        guard case .live(let saved)? = flow.visible(for: owner)?.1 else {
            Issue.record("The rollback receipt vanished")
            return
        }
        #expect(saved.canRollback == false)
    }

    @Test("An ambiguous mutation reply cannot be interpreted as a safe retry")
    func unknownOutcome() throws {
        var flow = ComposeReviewFlow()
        let state = ComposeBlockBuilderState(mode: .pro)
        let owner = try target(state)
        let preview = try live(state, &flow, token: UUID().uuidString)
        flow.execute(.apply, offered: preview, current: owner)
        let request = try #require(flow.pending(for: owner))
        let raw = Data("{}".utf8)
        let malformed = ComposeYAMLClient.liveReply(raw, status: 200, ticket: request)
        let interrupted = ComposeYAMLClient.transportFailure(.unavailable, mutation: true)
        for response in [malformed, interrupted] {
            guard case .failure(.uncertain) = response else { Issue.record("Unsafe retry"); return }
        }
        let sent = flow.take(request, current: owner)
        #expect(sent)
        _ = flow.finish(.live(.init(ComposeDiff())), for: request, current: owner, state: state)
        guard case .failure(.uncertain)? = flow.visible(for: owner)?.1 else { Issue.record("Invalid receipt"); return }
    }

    @Test("An advanced workspace cannot mutate a deployment through Pro controls")
    func advanced() throws {
        let state = ComposeBlockBuilderState(mode: .advanced)
        let owner = try target(state)
        var flow = ComposeReviewFlow()
        let checked = try live(state, &flow, token: UUID().uuidString)
        flow.execute(.apply, offered: checked, current: owner)
        #expect(flow.pending(for: owner) == nil)
        flow.discover(owner)
        #expect(flow.pending(for: owner) == nil)
    }
}

extension ComposeYAMLReviewTests {
    @MainActor
    @Test("An interrupted request leaves no spinner or reusable confirmation after remount")
    func interrupted() throws {
        let state = ComposeBlockBuilderState(mode: .pro)
        let owner = try target(state)
        let other = try target(state, account: "bob")
        var flow = ComposeReviewFlow()
        let preview = try live(state, &flow, token: UUID().uuidString)
        flow.execute(.apply, offered: preview, current: owner)
        let job = try #require(flow.pending(for: owner))
        let sent = flow.take(job, current: owner)
        try #require(sent)
        let notice = ComposeDeploymentNotice()
        notice.interrupt(flow.detach())
        notice.interrupt(flow.detach())
        #expect(flow.pending(for: owner) == nil)
        #expect(notice.visible(for: owner))
        #expect(!notice.visible(for: other))
        notice.interrupt(other)
        #expect(notice.visible(for: other))
        notice.acknowledge(other)
        #expect(!notice.visible(for: other))
        #expect(notice.visible(for: owner))
        var reopened = ComposeReviewFlow()
        let staleDispatch = reopened.take(job, current: owner)
        #expect(!staleDispatch)
        notice.acknowledge(owner)
        #expect(!notice.visible(for: owner))
    }

    @Test("A deployment error is distinct from a failure to parse the edited draft")
    func deploymentErrors() throws {
        var state = ComposeBlockBuilderState(mode: .pro)
        _ = ComposeBlockBuilderReducer.reduce(&state, .editYAML("unfinished"))
        let owner = try target(state)
        for restoring in [false, true] {
            var flow = ComposeReviewFlow()
            flow.discover(owner)
            let preview = try #require(flow.pending(for: owner))
            if restoring {
                let ready = ComposeBlockAPI.Preview(ComposeDiff(), operation: .rollback, token: UUID().uuidString, canRollback: true)
                _ = flow.finish(.live(ready), for: preview, current: owner, state: state)
                flow.execute(.rollback, offered: preview, current: owner)
            }
            let job = try #require(flow.pending(for: owner))
            #expect((job.mutation == .rollback) == restoring)
            let failure = ComposeReviewReply.failure(.source(.tooLarge))
            let action = flow.finish(failure, for: job, current: owner, state: state)
            #expect(action == nil)
            #expect(state.yamlDraft == "unfinished")
        }
    }

    @Test("A transport conflict after dispatch has an unknown outcome")
    func failedMutations() throws {
        for failure: ComposeReviewFailure in [.changed, .incompatible, .unavailable, .source(.invalid(line: nil, column: nil))] {
            let before = ComposeYAMLClient.transportFailure(failure, mutation: false)
            let after = ComposeYAMLClient.transportFailure(failure, mutation: true)
            guard case .failure(let original) = before, case .failure(.uncertain) = after else {
                Issue.record("A mutation failure changed retry semantics")
                continue
            }
            #expect(original == failure)
        }
        let state = ComposeBlockBuilderState(mode: .pro)
        var flow = ComposeReviewFlow()
        let owner = try target(state)
        let offer = try live(state, &flow, token: UUID().uuidString)
        flow.execute(.apply, offered: offer, current: owner)
        let job = try #require(flow.pending(for: owner))
        let data = Data(#"{"code":500,"error":"compose_restore_failed"}"#.utf8)
        let degraded = ComposeYAMLClient.liveReply(data, status: 500, ticket: job)
        let other = ComposeYAMLClient.liveReply(data, status: 502, ticket: job)
        guard case .failure(.degraded) = degraded, case .failure(.uncertain) = other else {
            Issue.record("Missing restore failure")
            return
        }
    }

    @Test("A ready rollback offer must specifically authorize rollback")
    func swappedReply() throws {
        let state = ComposeBlockBuilderState(mode: .pro)
        let owner = try target(state)
        let wrong = ComposeBlockAPI.Preview(ComposeDiff(), operation: .apply, token: UUID().uuidString, canRollback: true)
        for response in [wrong, ComposeBlockAPI.Preview(ComposeDiff())] {
            var flow = ComposeReviewFlow()
            flow.discover(owner)
            let request = try #require(flow.pending(for: owner))
            _ = flow.finish(.live(response), for: request, current: owner, state: state)
            guard case .failure(.incompatible)? = flow.visible(for: owner)?.1 else {
                Issue.record("Accepted a mismatched rollback offer")
                continue
            }
        }
        let draft = "🧱e\u{301}x"
        #expect(ComposeBlockCompletion.index(1, in: draft) == nil)
        #expect(ComposeBlockCompletion.index(3, in: draft) == nil)
        #expect(ComposeBlockCompletion.index(4, in: draft) == draft.index(before: draft.endIndex))
    }
}

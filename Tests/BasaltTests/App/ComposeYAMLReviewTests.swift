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

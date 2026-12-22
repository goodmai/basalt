import BasaltCore
import Foundation
import Observation

package struct ComposeReviewTarget: Sendable, Equatable {
    let session: LocalStudioScope
    let revision: UInt64
    let editing: Bool
    let pro: Bool

    package init?(state: ComposeBlockBuilderState, session: LocalStudioScope?, epoch: Int) {
        guard let session, session.epoch == epoch, state.canAccessStudio,
              !state.isEditingYAML || state.canEditRawYAML else { return nil }
        self.session = session
        self.revision = state.mutationGeneration
        self.editing = state.isEditingYAML
        self.pro = state.canEditRawYAML
    }

    func matches(_ state: ComposeBlockBuilderState) -> Bool {
        guard let current = Self(state: state, session: session, epoch: session.epoch) else { return false }
        return self == current
    }
}

package enum ComposeReviewFailure: Error, Sendable, Equatable {
    case access, unavailable, incompatible, ambiguous
    case source(ComposeBlockImportError)
    case changed, refused, notRunning, uncertain, degraded
}

package enum ComposeReviewReply: Sendable {
    case checked(warnings: Int, source: String)
    case live(ComposeBlockAPI.Preview)
    case preview(ComposeBlockDocument, ComposeYAMLDelta)
    case failure(ComposeReviewFailure)
}

package struct ComposeReviewFlow: Sendable {
    package struct Ticket: Sendable, Equatable {
        package let target: ComposeReviewTarget
        let generation: UInt64
        let liveSource: String?
        let deployment: Deployment?

        package var displayID: UInt64 { generation }
        package var mutation: ComposeBlockAPI.Operation? { deployment?.operation }
        package var discovering: Bool { deployment == .discover }

        init(target: ComposeReviewTarget, generation: UInt64, liveSource: String?, deployment: Deployment? = nil) {
            self.target = target
            self.generation = generation
            self.liveSource = liveSource
            self.deployment = deployment
        }

        func accepts(_ response: ComposeReviewReply) -> Bool {
            guard deployment != nil else { return true }
            switch response {
            case .failure, .live: return true
            case .checked, .preview: return false
            }
        }

        func acceptsCheck(_ source: String, state: ComposeBlockBuilderState) -> Bool {
            deployment == nil && !target.editing && liveSource == nil && source.utf8.elementsEqual(state.compiledYAML.utf8)
        }
    }

    private var generation: UInt64 = 0
    private var ticket: Ticket?
    private var reply: ComposeReviewReply?
    private var confirming: ComposeBlockDocument?
    private var dispatched = false

    package init() {}

    package mutating func begin(_ target: ComposeReviewTarget?) {
        generation &+= 1
        dispatched = false
        ticket = target.map { Ticket(target: $0, generation: generation, liveSource: nil) }
        reply = nil
        confirming = nil
    }

    package func pending(for current: ComposeReviewTarget?) -> Ticket? {
        guard ticket?.target == current, reply == nil else { return nil }
        return ticket
    }

    package func visible(for current: ComposeReviewTarget?) -> (Ticket, ComposeReviewReply)? {
        guard let ticket, ticket.target == current, let reply else { return nil }
        return (ticket, reply)
    }

    package mutating func preview(_ offered: Ticket, current: ComposeReviewTarget?) {
        guard let (ticket, result) = visible(for: current), ticket == offered, !ticket.target.editing,
              case .checked(_, let yaml) = result else { return }
        generation &+= 1
        self.ticket = Ticket(target: ticket.target, generation: generation, liveSource: yaml)
        reply = nil
    }

    package mutating func confirm(_ offered: Ticket, current: ComposeReviewTarget?) {
        guard let (ticket, response) = visible(for: current), ticket == offered,
              case .preview(let document, let delta) = response, delta.changed else { return }
        begin(ticket.target)
        confirming = document
    }

    package mutating func finish(
        _ result: ComposeReviewReply, for request: Ticket, current: ComposeReviewTarget?, state: ComposeBlockBuilderState
    ) -> ComposeBlockBuilderAction? {
        guard pending(for: current) == request, request.target.matches(state) else { return nil }
        reply = result
        defer { confirming = nil }
        if !request.accepts(result) {
            reply = .failure(request.mutation == nil ? .incompatible : .uncertain)
            return nil
        }
        switch result {
        case .failure(let failure):
            guard request.deployment == nil, request.target.editing, case .source(let error) = failure else { return nil }
            return .yamlImportFailed(error, generation: request.target.revision)
        case .checked(_, let source):
            if !request.acceptsCheck(source, state: state) {
                reply = .failure(.incompatible)
            }
        case .live(let result):
            record(result, for: request, state: state)
        case .preview(let document, _):
            guard request.target.editing, let draft = state.yamlDraft, draft.utf8.elementsEqual(document.yaml.utf8) else {
                reply = .failure(.incompatible)
                return nil
            }
            guard let confirming else { return nil }
            guard confirming == document, confirming.yaml.utf8.elementsEqual(document.yaml.utf8) else {
                reply = .failure(.incompatible)
                return nil
            }
            begin(nil)
            return .acceptYAML(document, generation: request.target.revision)
        }
        return nil
    }
}

package struct ComposeYAMLDelta: Sendable {
    package let firstLine: Int
    package let removed: String
    package let added: String
    package var changed: Bool { !removed.isEmpty || !added.isEmpty }

    package init(before: String, after: String) {
        let old = before.split(separator: "\n", omittingEmptySubsequences: false)
        let new = after.split(separator: "\n", omittingEmptySubsequences: false)
        let common = min(old.count, new.count)
        var prefix = 0
        while prefix < common, old[prefix].utf8.elementsEqual(new[prefix].utf8) { prefix += 1 }
        var suffix = 0
        while suffix < common - prefix, old[old.count - 1 - suffix].utf8.elementsEqual(new[new.count - 1 - suffix].utf8) {
            suffix += 1
        }
        firstLine = prefix + 1
        removed = old[prefix..<(old.count - suffix)].map { "- " + String($0) }.joined(separator: "\n")
        added = new[prefix..<(new.count - suffix)].map { "+ " + String($0) }.joined(separator: "\n")
    }
}

extension ComposeBlockBuilderState {
    package var reviewSource: String { isEditingYAML ? yamlDraft ?? "" : compiledYAML }

    package func linkAction(from source: String, to target: String) -> ComposeBlockBuilderAction? {
        guard canAccessStudio, !isEditingYAML, selectedNodeID == source, source != target else { return nil }
        if let edge = graph.edges.first(where: { $0.from == source && $0.to == target }) {
            guard graph.edges.filter({ $0.id == edge.id || ($0.from == source && $0.to == target) }).count == 1 else {
                return nil
            }
            return .removeEdge(id: edge.id)
        }
        guard canConnect(from: source, to: target) else { return nil }
        let edge = ComposeBlockEdge(from: source, to: target)
        guard !graph.edges.contains(where: { $0.id == edge.id }) else { return nil }
        return .addEdge(edge)
    }
}

package enum ComposeReviewCLI {
    package static func mirror(path: String, source: String) -> String? {
        guard !path.isEmpty, !path.unicodeScalars.contains(where: CharacterSet.controlCharacters.contains) else { return nil }
        let file = ProShellQuoter.singleQuote(path.hasPrefix("/") ? path : "./" + path)
        let digest = CanonicalManifestDigest.sha256Hex(of: Data(source.utf8))
        return "test \"$(shasum -a 256 < \(file) | cut -d ' ' -f1)\" = \(digest) && basalt compose config --file \(file)"
    }
}

extension ComposeReviewFlow {
    enum Deployment: Sendable, Equatable {
        case discover
        case execute(ComposeBlockAPI.Operation, String)

        var operation: ComposeBlockAPI.Operation? {
            guard case .execute(let operation, _) = self else { return nil }
            return operation
        }
    }

    package mutating func discover(_ current: ComposeReviewTarget?) {
        guard let current, current.pro, pending(for: current) == nil else { return }
        begin(current)
        ticket = Ticket(target: current, generation: generation, liveSource: nil, deployment: .discover)
    }

    package mutating func execute(
        _ operation: ComposeBlockAPI.Operation, offered: Ticket, current: ComposeReviewTarget?
    ) {
        guard let (source, reply) = visible(for: current), source == offered,
              source.target.pro, source.mutation == nil, case .live(let preview) = reply,
              preview.valid, preview.operation == operation, let token = preview.token else { return }
        switch operation {
        case .apply: guard source.liveSource != nil, source.deployment == nil else { return }
        case .rollback: guard source.deployment == .discover else { return }
        }
        begin(source.target)
        ticket = Ticket(
            target: source.target, generation: generation, liveSource: source.liveSource,
            deployment: .execute(operation, token)
        )
    }

    package mutating func take(_ request: Ticket, current: ComposeReviewTarget?) -> Bool {
        guard pending(for: current) == request else { return false }
        guard request.mutation != nil else { return true }
        guard !dispatched else { return false }
        dispatched = true
        return true
    }

    package mutating func detach() -> ComposeReviewTarget? {
        defer { begin(nil) }
        guard let ticket else { return nil }
        if case .failure(.uncertain) = reply { return ticket.target }
        guard reply == nil, ticket.mutation != nil, dispatched else { return nil }
        return ticket.target
    }

    private mutating func record(
        _ result: ComposeBlockAPI.Preview, for request: Ticket, state: ComposeBlockBuilderState
    ) {
        let expected = request.mutation == nil ? ComposeReviewFailure.incompatible : .uncertain
        guard result.valid else { reply = .failure(expected); return }
        switch request.deployment {
        case .execute:
            guard dispatched, result.status == .ready, result.token == nil,
                  result.canRollback == (request.mutation == .apply) else { reply = .failure(.uncertain); return }
        case .discover:
            guard result.status != .ready || result.operation == .rollback else {
                reply = .failure(.incompatible)
                return
            }
        case nil:
            guard result.operation != .rollback, request.liveSource?.utf8.elementsEqual(state.compiledYAML.utf8) == true
            else { reply = .failure(.incompatible); return }
        }
    }
}

@MainActor
@Observable
package final class ComposeDeploymentNotice {
    private struct Owner: Hashable {
        let base: URL
        let account: String

        init(_ target: ComposeReviewTarget) {
            (base, account) = (target.session.base, target.session.account)
        }
    }

    private var affected = Set<Owner>()

    package init() {}

    package func interrupt(_ target: ComposeReviewTarget?) {
        if let target { affected.insert(Owner(target)) }
    }

    package func visible(for target: ComposeReviewTarget?) -> Bool {
        guard let target, target.pro else { return false }
        return affected.contains(Owner(target))
    }

    package func acknowledge(_ target: ComposeReviewTarget?) {
        if let target, target.pro { affected.remove(Owner(target)) }
    }
}

package struct ComposeEditSequence: Sendable {
    private var binding: UInt64?
    private var latest: UInt64?

    package init() {}

    package func accepts(_ revision: UInt64, current: UInt64) -> Bool {
        revision == current || (binding == revision && latest == current)
    }

    package mutating func record(_ revision: UInt64, committed: UInt64) {
        (binding, latest) = (revision, committed)
    }
}

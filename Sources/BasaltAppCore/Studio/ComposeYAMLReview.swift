import BasaltCore
import Foundation

package struct ComposeReviewTarget: Sendable, Equatable {
    let session: LocalStudioScope
    let revision: UInt64
    let editing: Bool

    package init?(state: ComposeBlockBuilderState, session: LocalStudioScope?, epoch: Int) {
        guard let session, session.epoch == epoch, state.canAccessStudio,
              !state.isEditingYAML || state.canEditRawYAML else { return nil }
        self.session = session
        self.revision = state.mutationGeneration
        self.editing = state.isEditingYAML
    }

    func matches(_ state: ComposeBlockBuilderState) -> Bool {
        guard let current = Self(state: state, session: session, epoch: session.epoch) else { return false }
        return self == current
    }
}

package enum ComposeReviewFailure: Error, Sendable, Equatable {
    case access, unavailable, incompatible, ambiguous
    case source(ComposeBlockImportError)
    case changed, refused, notRunning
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

        func acceptsCheck(_ source: String, state: ComposeBlockBuilderState) -> Bool {
            !target.editing && liveSource == nil && source.utf8.elementsEqual(state.compiledYAML.utf8)
        }
    }

    private var generation: UInt64 = 0
    private var ticket: Ticket?
    private var reply: ComposeReviewReply?
    private var confirming: ComposeBlockDocument?

    package init() {}

    package mutating func begin(_ target: ComposeReviewTarget?) {
        generation &+= 1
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
        switch result {
        case .failure(let failure):
            guard request.target.editing, case .source(let error) = failure else { return nil }
            return .yamlImportFailed(error, generation: request.target.revision)
        case .checked(_, let source):
            if !request.acceptsCheck(source, state: state) {
                reply = .failure(.incompatible)
            }
        case .live:
            if request.liveSource?.utf8.elementsEqual(state.compiledYAML.utf8) != true { reply = .failure(.incompatible) }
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

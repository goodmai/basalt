import Foundation

public struct SimpleSelection: Codable, Equatable, Sendable {
    public enum Kind: String, Codable, Sendable {
        case model, adapter, compose
    }

    public let kind: Kind
    public let modelID: String
    public let id: String
    public let revision: String

    package static func validReference(_ kind: Kind, modelID: String, id: String) -> Bool {
        guard HuggingFaceHub.isRepoId(modelID), StudioAdmission.validModel(modelID) else { return false }
        if kind == .model { return id == modelID }
        return !id.contains("/") && HuggingFaceHub.isRepoId(id) && StudioAdmission.validRevision(id)
            && (kind != .adapter || !["none", "base"].contains(id.lowercased()))
    }

    package var isValid: Bool {
        Self.validReference(kind, modelID: modelID, id: id) && BasaltLockfile.isValidSHA256Hex(revision)
    }

    public init(kind: Kind, modelID: String, id: String, revision: String) {
        (self.kind, self.modelID, self.id, self.revision) = (kind, modelID, id, revision)
    }
}

public struct SimpleSelectionState: Codable, Equatable, Sendable {
    public let version: String
    public let current: SimpleSelection?
    public let previous: SimpleSelection?
    public let canRollback: Bool

    package var hasValidHistory: Bool {
        guard version == "empty" ? current == nil : UUID(uuidString: version)?.uuidString == version,
              canRollback ? current != nil : previous == nil else { return false }
        return current?.isValid != false && previous?.isValid != false && (previous == nil || previous != current)
    }

    public init(version: String, current: SimpleSelection?, previous: SimpleSelection?, canRollback: Bool) {
        (self.version, self.current, self.previous, self.canRollback) = (version, current, previous, canRollback)
    }
}

public struct SimpleSelectionPreview: Codable, Equatable, Sendable {
    public let version: String
    public let token: String
    public let current: SimpleSelection?
    public let proposed: SimpleSelection?
    public let rollback: Bool

    public init(version: String, token: String, current: SimpleSelection?, proposed: SimpleSelection?, rollback: Bool) {
        (self.version, self.token) = (version, token)
        (self.current, self.proposed, self.rollback) = (current, proposed, rollback)
    }
}

package struct SimpleAdapterIdentity: Equatable, Sendable {
    package let directory: URL
    package let namespace: String
    package let currentNamespace: @Sendable (@Sendable () -> Bool) -> String?

    package init(directory: URL, namespace: String, currentNamespace: @escaping @Sendable (@Sendable () -> Bool) -> String?) {
        (self.directory, self.namespace, self.currentNamespace) = (directory, namespace, currentNamespace)
    }

    package static func == (lhs: Self, rhs: Self) -> Bool {
        lhs.directory == rhs.directory && lhs.namespace == rhs.namespace
    }
}

package protocol SimpleAdapterSource: Actor {
    var simpleWeightsReady: Bool { get }
    func simpleAdapter(_ name: String) -> SimpleAdapterIdentity?
}

package struct SimpleServingIdentity: Equatable, Sendable {
    package let modelID: String
    package let path: String
    package let epoch: Int
    package let adapter: SimpleAdapterIdentity?
}

package protocol SimpleServingSource: Actor {
    func simpleIdentity(adapter: String?) async -> SimpleServingIdentity?
}

extension ModelOrchestratorActor: SimpleServingSource {
    package func simpleIdentity(adapter: String?) async -> SimpleServingIdentity? {
        let epoch = state.modelEpoch
        let name = currentModelId
        let path = state.modelPath
        func current() -> Bool {
            !Task.isCancelled && epoch == state.modelEpoch && name == currentModelId && state.modelPath == path
                && !path.isEmpty && state.pendingSwitch == nil && !state.isSleeping && !state.memoryTransition
        }
        guard current(), await engine.isLoaded, current(), await engine.activeDeltas.isEmpty, current() else { return nil }
        let source = engine as? any SimpleAdapterSource
        if let source {
            guard await source.simpleWeightsReady, current() else { return nil }
        }
        let registered: SimpleAdapterIdentity?
        if let adapter {
            guard let identity = await source?.simpleAdapter(adapter), current() else { return nil }
            registered = identity
        } else {
            registered = nil
        }
        let publicID = name != path && HuggingFaceHub.isRepoId(name) && StudioAdmission.validModel(name)
        return SimpleServingIdentity(
            modelID: publicID ? name : "local", path: path, epoch: epoch, adapter: registered
        )
    }
}

import Foundation
import BasaltCore

extension ComposeHost {
    func registerComposeAdapters(
        for spec: ComposeSpec,
        held: [String: ComposeHeld],
        home: URL = FileManager.default.homeDirectoryForCurrentUser
    ) async throws -> [String: [String: URL]] {
        var catalog: [String: [String: URL]] = [:]
        guard !spec.adapters.isEmpty else { return catalog }
        for (name, entry) in held {
            let directories = spec.adapters(forBase: name, home: home)
            guard !directories.isEmpty else { continue }
            try await Self.setAdapters(directories, on: entry)
            catalog[name] = directories
        }
        return catalog
    }

    func installAdapters(
        _ next: ComposeSpec, _ targets: [String: ComposeHeld], attempt: inout ComposeAttempt
    ) async throws {
        guard !next.adapters.isEmpty || !spec.adapters.isEmpty else { return }
        for name in targets.keys.sorted() {
            guard let entry = targets[name] else { continue }
            let directories = next.adapters(forBase: name)
            if !directories.isEmpty { attempt.nextAdapters[name] = directories }
            if attempt.diff.kept.contains(name) {
                guard (registered[name] ?? [:]) != directories else { continue }
                attempt.resetAdapters.insert(name)
            } else if directories.isEmpty { continue }
            try await Self.setAdapters(directories, on: entry)
        }
    }

    func recoverAdapters(_ names: Set<String>) async -> Bool {
        var complete = true
        for name in names {
            guard let entry = held[name] else {
                complete = false
                continue
            }
            do {
                try await Self.setAdapters(registered[name] ?? [:], on: entry)
            } catch {
                failures[name] = error.localizedDescription
                complete = false
            }
        }
        return complete
    }

    private static func setAdapters(_ directories: [String: URL], on entry: ComposeHeld) async throws {
        switch entry {
        case .resident(let orchestrator): try await orchestrator.loadAdapters(directories)
        case .onDemand(let onDemand): try await onDemand.setAdapters(directories)
        case .cloud, .decision, .onDemandDecision, .speaker, .onDemandSpeaker,
             .imageGenerator, .onDemandImageGenerator, .imageDecoder: break
        }
    }
}

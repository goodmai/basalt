import BasaltCore
import Darwin
import Foundation

enum MCPPathSecurity: Sendable {
    static func validateRegularFile(
        _ rawPath: String,
        allowedRoots: [URL],
        maxBytes: Int = VerifyLimits.maxCorpusBytes
    ) throws(MCPFailure) -> String {
        do throws(BasaltError) {
            return try VerifyPathPolicy.validateRegularFilePath(rawPath, allowedRoots: allowedRoots, maxBytes: maxBytes)
        } catch {
            throw .invalidParams(error.localizedDescription)
        }
    }

    static func validateDirectory(
        _ rawPath: String,
        allowedRoots: [URL]
    ) throws(MCPFailure) -> String {
        do throws(BasaltError) {
            return try VerifyPathPolicy.validateCheckpointDirectory(rawPath, allowedRoots: allowedRoots)
        } catch {
            throw .invalidParams(error.localizedDescription)
        }
    }

    static func isSafeSlugOrRepoID(_ raw: String) -> Bool {
        guard !raw.isEmpty,
              !raw.contains("\0"),
              !raw.contains("\\"),
              !raw.hasPrefix("/"),
              !raw.hasPrefix("."),
              !raw.hasPrefix("~"),
              !raw.contains("..") else {
            return false
        }
        let parts = raw.split(separator: "/", omittingEmptySubsequences: false)
        guard (1 ... 2).contains(parts.count) else { return false }
        return parts.allSatisfy(isSafeComponent)
    }

    static func validateOutputPath(
        _ rawPath: String,
        allowedRoots: [URL],
        defaultBase: URL?
    ) throws(MCPFailure) -> String {
        let trimmed = rawPath.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty, !trimmed.contains("\0"), !trimmed.contains("\\") else {
            throw .invalidParams("output path cannot be empty")
        }
        guard !allowedRoots.isEmpty else {
            throw .invalidParams("output path denied because no allowed roots are configured")
        }
        let candidatePath: String
        if isSafeSlugOrRepoID(trimmed) {
            guard let base = defaultBase ?? allowedRoots.first else {
                throw .invalidParams("output path denied because no base root is configured")
            }
            candidatePath = base.appending(path: trimmed).standardizedFileURL.path
        } else if trimmed.hasPrefix("/") || trimmed.hasPrefix("~/") {
            guard !trimmed.split(separator: "/").contains("..") else {
                throw .invalidParams("output path cannot contain '..'")
            }
            let expanded = (trimmed as NSString).expandingTildeInPath
            guard !expanded.isEmpty, !expanded.contains("\0") else {
                throw .invalidParams("output path cannot be empty")
            }
            candidatePath = URL(fileURLWithPath: expanded).standardizedFileURL.path
        } else {
            throw .invalidParams("output path must be a safe name or an absolute path inside an allowed root")
        }
        return try validateMatchedOutputPath(candidatePath, allowedRoots: allowedRoots)
    }

    static func validateComposeSourceAdapter(
        _ rawAdapter: String,
        adapterRoots: [URL]
    ) throws(MCPFailure) -> String {
        let trimmed = rawAdapter.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty, !trimmed.contains("\0") else {
            throw .invalidParams("compose: source adapter cannot be empty")
        }
        if let repoId = strippedRepoPrefix(trimmed) {
            try validateCachedRepo(repoId, adapterRoots: adapterRoots)
            return ServedAdapterSource.repositoryPrefix + repoId
        }
        let expanded = (trimmed as NSString).expandingTildeInPath
        if !FileManager.default.fileExists(atPath: expanded), ModelsController.isRepoId(trimmed) {
            try validateCachedRepo(trimmed, adapterRoots: adapterRoots)
            return trimmed
        }
        return try validateDirectory(trimmed, allowedRoots: adapterRoots)
    }

    private static func validateCachedRepo(_ repoId: String, adapterRoots: [URL]) throws(MCPFailure) {
        guard ModelsController.isRepoId(repoId) else {
            throw .invalidParams("compose: invalid adapter repository id '\(repoId)'")
        }
        if let cached = ServedAdapterSource.cachedDirectory(for: repoId) {
            _ = try validateDirectory(cached.path, allowedRoots: VerifyPathPolicy.defaultAllowedRoots() + adapterRoots)
        }
    }

    private static func strippedRepoPrefix(_ raw: String) -> String? {
        if raw.hasPrefix(ServedAdapterSource.repositoryPrefix) {
            return String(raw.dropFirst(ServedAdapterSource.repositoryPrefix.count))
        }
        if raw.hasPrefix("repo:") {
            return String(raw.dropFirst(5))
        }
        return nil
    }

    private static func isSafeComponent(_ part: Substring) -> Bool {
        guard let first = part.first,
              first.isASCII,
              first.isLetter || first.isNumber,
              part.count <= 96,
              !part.contains("..") else {
            return false
        }
        return part.allSatisfy { $0.isASCII && ($0.isLetter || $0.isNumber || "-_.".contains($0)) }
    }

    private static func validateMatchedOutputPath(
        _ candidatePath: String,
        allowedRoots: [URL]
    ) throws(MCPFailure) -> String {
        guard let matched = matchOutputRoot(candidatePath, allowedRoots: allowedRoots) else {
            throw .invalidParams("output path must reside inside an allowed root")
        }
        guard !matched.components.isEmpty,
              !matched.components.contains("."),
              !matched.components.contains("..") else {
            throw .invalidParams("output path must reside strictly inside an allowed root")
        }
        var current = matched.rootCanonical
        var st = stat()
        for (index, part) in matched.components.enumerated() {
            current = (current as NSString).appendingPathComponent(part)
            if Darwin.lstat(current, &st) == 0 {
                if (st.st_mode & S_IFMT) == S_IFLNK {
                    throw .invalidParams("symbolic links are not permitted in output path")
                }
                if index < matched.components.count - 1, (st.st_mode & S_IFMT) != S_IFDIR {
                    throw .invalidParams("output parent path is not a directory")
                }
            } else if errno != ENOENT {
                throw .invalidParams("cannot inspect output path")
            }
        }
        guard VerifyPathPolicy.isContained(current, under: [matched.rootCanonical]),
              current != matched.rootCanonical else {
            throw .invalidParams("output path escapes allowed root boundary")
        }
        return current
    }

    private static func matchOutputRoot(
        _ candidatePath: String,
        allowedRoots: [URL]
    ) -> (rootCanonical: String, components: [String])? {
        for root in allowedRoots {
            let rootStd = root.standardizedFileURL.path
            var st = stat()
            if Darwin.lstat(rootStd, &st) == 0, (st.st_mode & S_IFMT) == S_IFLNK {
                continue
            }
            let rootCan = root.resolvingSymlinksInPath().standardizedFileURL.path
            for candidateRoot in [rootStd, rootCan] {
                let prefix = candidateRoot.hasSuffix("/") ? candidateRoot : candidateRoot + "/"
                if candidatePath.hasPrefix(prefix) {
                    let tail = String(candidatePath.dropFirst(prefix.count))
                    let parts = tail.split(separator: "/").map(String.init)
                    return (rootCan, parts)
                }
            }
        }
        return nil
    }
}

extension ResearchCall {
    func validated(harnessRoots: [URL], adapterRoots: [URL]) throws(MCPFailure) -> ResearchCall {
        switch self {
        case .adapter(.directory(let dir), let gate):
            let validatedDir = try MCPPathSecurity.validateDirectory(dir, allowedRoots: adapterRoots)
            return .adapter(.directory(validatedDir), gate: gate)
        case .train(var request):
            try request.validatePaths(harnessRoots: harnessRoots, adapterRoots: adapterRoots)
            return .train(request)
        case .trainJepa(var request):
            try request.validatePaths(harnessRoots: harnessRoots, adapterRoots: adapterRoots)
            return .trainJepa(request)
        case .platonicViewSearch(var request):
            try request.validatePaths(harnessRoots: harnessRoots, adapterRoots: adapterRoots)
            return .platonicViewSearch(request)
        case .platonicReason(var request):
            try request.validatePaths(harnessRoots: harnessRoots, adapterRoots: adapterRoots)
            return .platonicReason(request)
        case .distill(var request):
            try request.validatePaths(harnessRoots: harnessRoots, adapterRoots: adapterRoots)
            return .distill(request)
        case .describe, .tensors, .tensor, .promptCache, .trace, .intervene, .delta, .overlays, .undo, .compare,
             .adapter(.rankOne, _), .gate, .pack, .contrast, .commitSteering, .traceTokens, .activationContrast:
            return self
        }
    }
}

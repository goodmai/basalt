import Darwin
import Foundation

public enum SessionScratchpadScope: String, Sendable, Equatable {
    case scratchpad
    case workspace
}

public struct ResolvedScratchpadPath: Sendable, Equatable {
    public let rawInput: String
    public let scope: SessionScratchpadScope
    public let rootURL: URL
    public let relativePath: String
    public let resolvedURL: URL
    public let section: String?

    public var isRootDirectory: Bool {
        relativePath.isEmpty
    }
}

public struct SessionScratchpadResolver: Sendable, Equatable {
    public let scratchpadRoot: URL
    public let workspaceRoot: URL?

    public init(scratchpadRoot: URL, workspaceRoot: URL? = nil) throws(SessionFileError) {
        self.scratchpadRoot = try SessionSecureFileIO.ensureDirectory(at: scratchpadRoot)
        if let workspaceRoot {
            self.workspaceRoot = try SessionSecureFileIO.canonicalExistingDirectory(at: workspaceRoot)
        } else {
            self.workspaceRoot = nil
        }
    }

    public static func defaultScratchpadRoot(
        sessionID: String,
        baseDirectory: URL? = nil
    ) throws(SessionFileError) -> URL {
        guard SessionSecureFileIO.isSafeRelativePath(sessionID), !sessionID.contains("/") else {
            throw .invalidPath(sessionID)
        }
        let base = baseDirectory ?? FileManager.default.homeDirectoryForCurrentUser
            .appending(component: ".basalt")
            .appending(component: "scratchpad")
        return base.appending(component: sessionID, directoryHint: .isDirectory)
    }

    public func resolve(_ rawPath: String) throws(SessionFileError) -> ResolvedScratchpadPath {
        let trimmed = rawPath.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty, !trimmed.contains("\0") else {
            throw .invalidPath(rawPath)
        }
        let split = splitSectionFragment(trimmed)
        let pathPart = split.path
        if let scratchRel = stripScratchpadPrefix(pathPart) {
            return try buildResolved(
                rawInput: rawPath,
                scope: .scratchpad,
                root: scratchpadRoot,
                rawRelative: scratchRel,
                section: split.section
            )
        }
        if containsUnanchoredMacro(pathPart) {
            throw .invalidPath(rawPath)
        }
        guard let workspaceRoot else {
            throw .pathEscapesRoot(rawPath)
        }
        if pathPart.hasPrefix("/") {
            return try resolveAbsoluteInsideWorkspace(
                rawInput: rawPath,
                absolutePath: pathPart,
                workspaceRoot: workspaceRoot,
                section: split.section
            )
        }
        return try buildResolved(
            rawInput: rawPath,
            scope: .workspace,
            root: workspaceRoot,
            rawRelative: pathPart,
            section: split.section
        )
    }

    public func readText(
        at rawPath: String,
        maxBytes: Int64 = 1_048_576
    ) throws(SessionFileError) -> String {
        let resolved = try resolve(rawPath)
        guard !resolved.isRootDirectory else {
            throw .notRegularFile(rawPath)
        }
        let data = try SessionSecureFileIO.readRegularFile(
            root: resolved.rootURL,
            relativePath: resolved.relativePath,
            maxBytes: maxBytes
        )
        let text = String(decoding: data, as: UTF8.self)
        if let section = resolved.section,
           let extracted = MarkdownFileRefScanner.extractSection(section, from: text) {
            return extracted
        }
        return text
    }

    public func writeText(
        _ text: String,
        to rawPath: String
    ) throws(SessionFileError) {
        let resolved = try resolve(rawPath)
        guard resolved.scope == .scratchpad, !resolved.isRootDirectory else {
            throw .pathEscapesRoot(rawPath)
        }
        try SessionSecureFileIO.writeAtomicFile(
            root: resolved.rootURL,
            relativePath: resolved.relativePath,
            data: Data(text.utf8)
        )
    }
}

private extension SessionScratchpadResolver {
    func splitSectionFragment(_ input: String) -> (path: String, section: String?) {
        guard let hashIndex = input.firstIndex(of: "#") else {
            return (input, nil)
        }
        let path = String(input[..<hashIndex])
        let frag = String(input[input.index(after: hashIndex)...])
        return (path, frag.isEmpty ? nil : frag)
    }

    func stripScratchpadPrefix(_ path: String) -> String? {
        if path == "$M" || path == "${M}" { return "" }
        if path.hasPrefix("$M/") { return String(path.dropFirst(3)) }
        if path.hasPrefix("${M}/") { return String(path.dropFirst(5)) }
        return nil
    }

    func containsUnanchoredMacro(_ path: String) -> Bool {
        path.contains("$M") || path.contains("${M}")
    }

    func resolveAbsoluteInsideWorkspace(
        rawInput: String,
        absolutePath: String,
        workspaceRoot: URL,
        section: String?
    ) throws(SessionFileError) -> ResolvedScratchpadPath {
        let rootPath = workspaceRoot.path
        let prefix = rootPath.hasSuffix("/") ? rootPath : rootPath + "/"
        if absolutePath == rootPath {
            return ResolvedScratchpadPath(
                rawInput: rawInput,
                scope: .workspace,
                rootURL: workspaceRoot,
                relativePath: "",
                resolvedURL: workspaceRoot,
                section: section
            )
        }
        let expanded = URL(fileURLWithPath: absolutePath).standardizedFileURL.path
        let candidate = SessionSecureFileIO.canonicalPath(expanded) ?? expanded
        if candidate == rootPath {
            return ResolvedScratchpadPath(
                rawInput: rawInput,
                scope: .workspace,
                rootURL: workspaceRoot,
                relativePath: "",
                resolvedURL: workspaceRoot,
                section: section
            )
        }
        guard candidate.hasPrefix(prefix) else {
            throw .pathEscapesRoot(rawInput)
        }
        let relative = String(candidate.dropFirst(prefix.count))
        return try buildResolved(
            rawInput: rawInput,
            scope: .workspace,
            root: workspaceRoot,
            rawRelative: relative,
            section: section
        )
    }

    func buildResolved(
        rawInput: String,
        scope: SessionScratchpadScope,
        root: URL,
        rawRelative: String,
        section: String?
    ) throws(SessionFileError) -> ResolvedScratchpadPath {
        let segments = try SessionSecureFileIO.normalizeRelativeSegments(rawRelative)
        try verifyNoExistingSymlinkPrefix(root: root, segments: segments)
        let relativePath = segments.joined(separator: "/")
        let resolvedURL = segments.reduce(root) { current, segment in
            current.appending(component: segment)
        }
        return ResolvedScratchpadPath(
            rawInput: rawInput,
            scope: scope,
            rootURL: root,
            relativePath: relativePath,
            resolvedURL: resolvedURL,
            section: section
        )
    }

    func verifyNoExistingSymlinkPrefix(
        root: URL,
        segments: [String]
    ) throws(SessionFileError) {
        var cursor = root
        for segment in segments {
            cursor = cursor.appending(component: segment)
            var st = stat()
            if Darwin.lstat(cursor.path, &st) == 0 {
                if (st.st_mode & S_IFMT) == S_IFLNK {
                    throw .symlinkBlocked(cursor.path)
                }
            } else if errno == ENOENT {
                break
            } else {
                throw .ioFailure("lstat failed for '\(cursor.path)'")
            }
        }
    }
}

import Foundation

public actor ProjectMemoryStore {
    public let rootDirectory: URL
    public let fileName: String
    public let maxLines: Int
    public let maxFileBytes: Int64

    public init(
        rootDirectory: URL,
        fileName: String = "memory.md",
        maxLines: Int = ProjectMemoryLedger.defaultMaxLines,
        maxFileBytes: Int64 = 1_048_576
    ) throws(SessionFileError) {
        guard SessionSecureFileIO.isSafeRelativePath(fileName), !fileName.contains("/") else {
            throw .invalidPath(fileName)
        }
        self.rootDirectory = try SessionSecureFileIO.ensureDirectory(at: rootDirectory)
        self.fileName = fileName
        self.maxLines = max(0, maxLines)
        self.maxFileBytes = max(1024, maxFileBytes)
    }

    public func load() throws(SessionFileError) -> String {
        do {
            let data = try SessionSecureFileIO.readRegularFile(
                root: rootDirectory,
                relativePath: fileName,
                maxBytes: maxFileBytes
            )
            return String(decoding: data, as: UTF8.self)
        } catch .fileNotFound {
            return ""
        }
    }

    public func loadLedger() throws(SessionFileError) -> ProjectMemoryLedger {
        ProjectMemoryLedger.parse(try load())
    }

    public func apply(_ diff: ProjectMemoryDiff) throws(SessionFileError) -> ProjectMemoryApplyOutcome {
        var ledger = try loadLedger()
        let outcome = ledger.apply(diff, maxLines: maxLines)
        try SessionSecureFileIO.writeAtomicFile(
            root: rootDirectory,
            relativePath: fileName,
            data: Data(outcome.markdown.utf8)
        )
        return outcome
    }

    public func overwrite(_ markdown: String) throws(SessionFileError) -> ProjectMemoryApplyOutcome {
        var ledger = ProjectMemoryLedger.parse(markdown)
        let trimmed = ledger.enforceLineBudget(maxLines: maxLines)
        let rendered = ledger.render()
        let lineCount = rendered.isEmpty ? 0 : rendered.split(separator: "\n", omittingEmptySubsequences: false).count
        try SessionSecureFileIO.writeAtomicFile(
            root: rootDirectory,
            relativePath: fileName,
            data: Data(rendered.utf8)
        )
        return ProjectMemoryApplyOutcome(
            markdown: rendered,
            lineCount: lineCount,
            addedCount: 0,
            updatedCount: 0,
            deletedCount: 0,
            trimmedCount: trimmed,
            warnings: []
        )
    }
}

import Foundation
import BasaltCore

public struct HFEDrawCheckpointRecord: Sendable, Codable, Equatable {
    public var promptID: String
    public var drawIndex: Int
    public var result: HFEDrawResult

    public init(promptID: String, drawIndex: Int, result: HFEDrawResult) {
        self.promptID = promptID
        self.drawIndex = drawIndex
        self.result = result
    }

    public var key: String { "\(promptID)#\(drawIndex)" }

    enum CodingKeys: String, CodingKey {
        case promptID = "prompt_id"
        case drawIndex = "draw_index"
        case result
    }
}

public actor HFECheckpointStore {
    public let fileURL: URL
    private var completedByKey: [String: HFEDrawResult] = [:]
    private var skippedCorruptLines = 0

    public init(fileURL: URL) {
        self.fileURL = fileURL.standardizedFileURL
    }

    public func loadExisting() throws -> (completedCount: Int, skippedCorruptLines: Int) {
        let path = fileURL.path
        guard !path.isEmpty, !path.contains("\0"),
              !path.split(separator: "/", omittingEmptySubsequences: false).contains("..") else {
            throw BenchmarkError.invalidResponse("unsafe checkpoint path '\(path)'")
        }
        let fd = Darwin.open(path, O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC)
        if fd < 0 {
            if errno == ENOENT {
                completedByKey = [:]
                skippedCorruptLines = 0
                return (0, 0)
            }
            let detail = errno == ELOOP ? "symbolic links are not permitted" : String(cString: strerror(errno))
            throw BenchmarkError.invalidResponse("failed to open HFE checkpoint '\(path)': \(detail)")
        }
        _ = Darwin.close(fd)
        let data = try HFEFileGuard.readRegularFileNoFollow(at: fileURL, under: nil, maxBytes: HFEFileGuard.maxDatasetBytes)
        let text = String(decoding: data, as: UTF8.self)
        let decoder = JSONDecoder()
        var loaded: [String: HFEDrawResult] = [:]
        var skipped = 0
        for rawLine in text.split(whereSeparator: \.isNewline) {
            let trimmed = rawLine.trimmingCharacters(in: .whitespacesAndNewlines)
            if trimmed.isEmpty { continue }
            if let rec = try? decoder.decode(HFEDrawCheckpointRecord.self, from: Data(trimmed.utf8)) {
                loaded[rec.key] = rec.result
            } else {
                skipped += 1
            }
        }
        completedByKey = loaded
        skippedCorruptLines = skipped
        return (loaded.count, skipped)
    }

    public func existingResult(promptID: String, drawIndex: Int) -> HFEDrawResult? {
        completedByKey["\(promptID)#\(drawIndex)"]
    }

    public func append(_ result: HFEDrawResult) async throws {
        let record = HFEDrawCheckpointRecord(promptID: result.promptID, drawIndex: result.drawIndex, result: result)
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys, .withoutEscapingSlashes]
        encoder.nonConformingFloatEncodingStrategy = .convertToString(
            positiveInfinity: "inf", negativeInfinity: "-inf", nan: "nan"
        )
        var lineData = try encoder.encode(record)
        lineData.append(0x0A)
        let url = fileURL
        try withTaskCancellationShield {
            try Self.appendPrivateLine(lineData, to: url)
        }
        completedByKey[record.key] = result
    }

    public func allCompletedDraws() -> [HFEDrawResult] {
        completedByKey.values.sorted { lhs, rhs in
            if lhs.familyID != rhs.familyID { return lhs.familyID < rhs.familyID }
            if lhs.variantIndex != rhs.variantIndex { return lhs.variantIndex < rhs.variantIndex }
            if lhs.promptID != rhs.promptID { return lhs.promptID < rhs.promptID }
            return lhs.drawIndex < rhs.drawIndex
        }
    }

    public func stats() -> (completed: Int, skippedCorrupt: Int) {
        (completedByKey.count, skippedCorruptLines)
    }

    private static func appendPrivateLine(_ data: Data, to url: URL) throws {
        try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        let path = url.path
        let fd = Darwin.open(path, O_WRONLY | O_CREAT | O_APPEND | O_NOFOLLOW | O_CLOEXEC, 0o600)
        if fd < 0 {
            let code = errno
            let detail = code == ELOOP ? "symbolic links are not permitted" : String(cString: strerror(code))
            throw BenchmarkError.invalidResponse("failed to write HFE checkpoint '\(path)': \(detail)")
        }
        var closed = false
        defer { if !closed { _ = Darwin.close(fd) } }
        var st = stat()
        guard Darwin.fstat(fd, &st) == 0, (st.st_mode & S_IFMT) == S_IFREG else {
            throw BenchmarkError.invalidResponse("HFE checkpoint '\(path)' must be a regular file")
        }
        _ = Darwin.fchmod(fd, 0o600)
        var writeErr: Int32?
        data.withUnsafeBytes { raw in
            guard let base = raw.baseAddress else { return }
            var offset = 0
            while offset < raw.count {
                let n = Darwin.write(fd, base.advanced(by: offset), raw.count - offset)
                if n < 0 {
                    if errno == EINTR { continue }
                    writeErr = errno
                    return
                }
                offset += n
            }
        }
        if let writeErr {
            throw BenchmarkError.invalidResponse("HFE checkpoint write failed: \(String(cString: strerror(writeErr)))")
        }
        _ = Darwin.fsync(fd)
        closed = true
        _ = Darwin.close(fd)
    }
}

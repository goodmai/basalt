import BasaltCore
import Darwin
import Foundation

public struct PostizHTTPRequest: Sendable, Equatable {
    public let method: String
    public let path: String
    public let queryItems: [URLQueryItem]
    public let headers: [String: String]
    public let body: Data?

    public init(
        method: String,
        path: String,
        queryItems: [URLQueryItem] = [],
        headers: [String: String] = [:],
        body: Data? = nil
    ) {
        self.method = method
        self.path = path
        self.queryItems = queryItems
        self.headers = headers
        self.body = body
    }
}

public struct PostizHTTPResponse: Sendable, Equatable {
    public let statusCode: Int
    public let headers: [String: String]
    public let body: Data

    public init(statusCode: Int, headers: [String: String] = [:], body: Data = Data()) {
        self.statusCode = statusCode
        self.headers = headers
        self.body = body
    }

    public func headerValue(named name: String) -> String? {
        let target = name.lowercased()
        for (key, value) in headers where key.lowercased() == target {
            return value
        }
        return nil
    }
}

public protocol PostizHTTPTransport: Sendable {
    func send(_ request: PostizHTTPRequest, pinnedBaseURL: URL, apiKey: String) async throws -> PostizHTTPResponse
}

final class PostizRedirectGuard: NSObject, URLSessionTaskDelegate, Sendable {
    let originalOrigin: URL

    init(originalOrigin: URL) {
        self.originalOrigin = originalOrigin
    }

    func urlSession(
        _ session: URLSession,
        task: URLSessionTask,
        willPerformHTTPRedirection response: HTTPURLResponse,
        newRequest request: URLRequest
    ) async -> URLRequest? {
        PostizEndpointPolicy.sanitizeRedirectRequest(request, originalOrigin: originalOrigin)
    }
}

public struct URLSessionPostizTransport: PostizHTTPTransport {
    private let timeoutSeconds: TimeInterval

    public init(timeoutSeconds: TimeInterval = 30) {
        self.timeoutSeconds = timeoutSeconds
    }

    public func send(_ request: PostizHTTPRequest, pinnedBaseURL: URL, apiKey: String) async throws -> PostizHTTPResponse {
        let cleanPath = request.path.hasPrefix("/") ? String(request.path.dropFirst()) : request.path
        var url = pinnedBaseURL.appending(path: cleanPath)
        if !request.queryItems.isEmpty, var components = URLComponents(url: url, resolvingAgainstBaseURL: true) {
            components.queryItems = request.queryItems
            if let composed = components.url { url = composed }
        }
        var urlRequest = URLRequest(url: url)
        urlRequest.httpMethod = request.method
        urlRequest.httpBody = request.body
        urlRequest.timeoutInterval = timeoutSeconds
        urlRequest.cachePolicy = .reloadIgnoringLocalCacheData
        urlRequest.setValue(apiKey, forHTTPHeaderField: "Authorization")
        for (key, value) in request.headers where key.lowercased() != "authorization" {
            urlRequest.setValue(value, forHTTPHeaderField: key)
        }
        let configuration = URLSessionConfiguration.ephemeral
        configuration.urlCache = nil
        configuration.httpCookieStorage = nil
        configuration.timeoutIntervalForRequest = timeoutSeconds
        let session = URLSession(configuration: configuration)
        defer { session.finishTasksAndInvalidate() }
        let delegate = PostizRedirectGuard(originalOrigin: pinnedBaseURL)
        let (data, response) = try await session.data(for: urlRequest, delegate: delegate)
        guard let http = response as? HTTPURLResponse else {
            throw PostizError.upstreamRejected(status: 502, redactedCode: "non_http_response")
        }
        var mappedHeaders: [String: String] = [:]
        for (key, value) in http.allHeaderFields {
            mappedHeaders[String(describing: key)] = String(describing: value)
        }
        return PostizHTTPResponse(statusCode: http.statusCode, headers: mappedHeaders, body: data)
    }
}

public protocol PostizLedgerPersistence: Sendable {
    func loadAll() throws(PostizError) -> [PostizReservationRecord]
    func append(_ record: PostizReservationRecord) throws(PostizError)
    func atomicClaim(_ record: PostizReservationRecord, minCadenceMinutes: Int) throws(PostizError) -> PostizReservationRecord?
    func appendIfUnchanged(_ record: PostizReservationRecord, expectedUpdatedAtMs: Int64) throws(PostizError) -> PostizReservationRecord?
}

extension PostizLedgerPersistence {
    public func atomicClaim(_ record: PostizReservationRecord) throws(PostizError) -> PostizReservationRecord? {
        try atomicClaim(record, minCadenceMinutes: 0)
    }

    public func atomicClaim(_ record: PostizReservationRecord, minCadenceMinutes: Int) throws(PostizError) -> PostizReservationRecord? {
        let existing = try loadAll()
        if let found = existing.last(where: { $0.scopeKey == record.scopeKey }) {
            return found
        }
        try Self.enforceCadence(for: record, existing: existing, minCadenceMinutes: minCadenceMinutes)
        try append(record)
        return nil
    }

    public func appendIfUnchanged(_ record: PostizReservationRecord, expectedUpdatedAtMs: Int64) throws(PostizError) -> PostizReservationRecord? {
        let existing = try loadAll()
        if let latest = existing.last(where: { $0.reservationID == record.reservationID }),
           latest.updatedAtMs != expectedUpdatedAtMs
            || !PostizReservationScope.matchesPinnedBaseURL(latest.pinnedBaseURL, record.pinnedBaseURL) {
            return latest
        }
        try append(record)
        return nil
    }

    static func enforceCadence(
        for candidate: PostizReservationRecord,
        existing: [PostizReservationRecord],
        minCadenceMinutes: Int
    ) throws(PostizError) {
        guard case .schedule(let targetAt) = candidate.mode, minCadenceMinutes > 0 else { return }
        var latestByID: [String: PostizReservationRecord] = [:]
        for entry in existing {
            latestByID[entry.reservationID] = entry
        }
        let targetIDs = Set(candidate.receipts.map(\.integrationID))
        for record in latestByID.values where record.principalID == candidate.principalID {
            guard case .schedule(let prevAt) = record.mode else { continue }
            if record.allFailed { continue }
            let overlaps = record.receipts.contains { targetIDs.contains($0.integrationID) }
            guard overlaps else { continue }
            try PostizPayloadBuilder.validateCadence(
                mode: .schedule(scheduledAtISO8601: targetAt),
                minCadenceMinutes: minCadenceMinutes,
                lastScheduledAtISO8601: prevAt
            )
        }
    }
}

public struct FilePostizLedgerStore: PostizLedgerPersistence {
    public static let defaultMaxBytes = 32 * 1024 * 1024
    public static let defaultOutcomeHeadroomBytes = 64 * 1024

    public let url: URL
    public let maxBytes: Int
    public let outcomeHeadroomBytes: Int

    public init(
        url: URL,
        maxBytes: Int = FilePostizLedgerStore.defaultMaxBytes,
        outcomeHeadroomBytes: Int? = nil
    ) {
        self.url = url
        self.maxBytes = max(1, maxBytes)
        self.outcomeHeadroomBytes = max(0, outcomeHeadroomBytes ?? min(Self.defaultOutcomeHeadroomBytes, self.maxBytes / 4))
    }

    public func loadAll() throws(PostizError) -> [PostizReservationRecord] {
        let fd = Darwin.open(url.path, O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC)
        if fd < 0 {
            if errno == ENOENT { return [] }
            throw .storageFailure(redactedCode: "ledger_open_failed")
        }
        defer { Darwin.close(fd) }
        var statInfo = stat()
        guard fstat(fd, &statInfo) == 0, (statInfo.st_mode & S_IFMT) == S_IFREG else {
            throw .storageFailure(redactedCode: "ledger_not_regular_file")
        }
        let data = try readAllBytes(fd: fd)
        let decoder = JSONDecoder()
        var records: [PostizReservationRecord] = []
        for line in data.split(separator: UInt8(ascii: "\n")) where !line.isEmpty {
            do {
                records.append(try decoder.decode(PostizReservationRecord.self, from: Data(line)))
            } catch {
                throw .storageFailure(redactedCode: "ledger_corrupt_line")
            }
        }
        return records
    }

    public func append(_ record: PostizReservationRecord) throws(PostizError) {
        try ensureParentDirectory()
        let encoded = try Self.encodeRecord(record)
        let currentSize = try currentFileSize()
        guard Self.fitsWithinMaxBytes(currentSize: currentSize, additional: encoded.count, maxBytes: maxBytes) else {
            throw .storageFailure(redactedCode: "ledger_capacity_exceeded")
        }
        try appendEncoded(encoded)
    }

    public func atomicClaim(_ record: PostizReservationRecord, minCadenceMinutes: Int) throws(PostizError) -> PostizReservationRecord? {
        try withFileLock { () throws(PostizError) in
            let entries = try loadAll()
            if let found = entries.last(where: { $0.scopeKey == record.scopeKey }) {
                return found
            }
            try Self.enforceCadence(for: record, existing: entries, minCadenceMinutes: minCadenceMinutes)
            let encoded = try Self.encodeRecord(record)
            let claimHeadroom = try outcomeHeadroom(for: record, encodedCount: encoded.count)
            let outstanding = try outstandingReservedHeadroom(from: entries)
            let claimTotal = try Self.checkedAdd(encoded.count, claimHeadroom)
            let required = try Self.checkedAdd(claimTotal, outstanding)
            try ensureCapacity(requiredBytes: required, entries: entries)
            try appendEncoded(encoded)
            return nil
        }
    }

    public func appendIfUnchanged(_ record: PostizReservationRecord, expectedUpdatedAtMs: Int64) throws(PostizError) -> PostizReservationRecord? {
        try withFileLock { () throws(PostizError) in
            let entries = try loadAll()
            if let latest = entries.last(where: { $0.reservationID == record.reservationID }),
               latest.updatedAtMs != expectedUpdatedAtMs
                || !PostizReservationScope.matchesPinnedBaseURL(latest.pinnedBaseURL, record.pinnedBaseURL) {
                return latest
            }
            let encoded = try Self.encodeRecord(record)
            let remaining = try outstandingReservedHeadroom(from: entries, excludingID: record.reservationID)
            let required = try Self.checkedAdd(encoded.count, remaining)
            try ensureCapacity(requiredBytes: required, entries: entries)
            try appendEncoded(encoded)
            return nil
        }
    }

    @discardableResult
    public func compact() throws(PostizError) -> Int {
        try withFileLock { () throws(PostizError) in
            let entries = try loadAll()
            return try compactLocked(entries: entries)
        }
    }
}

extension FilePostizLedgerStore {
    private static func encodeRecord(_ record: PostizReservationRecord) throws(PostizError) -> Data {
        do {
            let encoder = JSONEncoder()
            encoder.outputFormatting = [.sortedKeys]
            var payload = try encoder.encode(record)
            payload.append(UInt8(ascii: "\n"))
            return payload
        } catch {
            throw .storageFailure(redactedCode: "ledger_encode_failed")
        }
    }

    private static func latestRecords(from entries: [PostizReservationRecord]) -> [PostizReservationRecord] {
        var order: [String] = []
        var latestByID: [String: PostizReservationRecord] = [:]
        for entry in entries {
            if latestByID[entry.reservationID] == nil {
                order.append(entry.reservationID)
            }
            latestByID[entry.reservationID] = entry
        }
        return order.compactMap { latestByID[$0] }
    }

    private static func checkedAdd(_ lhs: Int, _ rhs: Int) throws(PostizError) -> Int {
        guard lhs >= 0, rhs >= 0 else {
            throw .storageFailure(redactedCode: "ledger_capacity_exceeded")
        }
        let (sum, overflow) = lhs.addingReportingOverflow(rhs)
        guard !overflow else {
            throw .storageFailure(redactedCode: "ledger_capacity_exceeded")
        }
        return sum
    }

    private static func checkedMultiply(_ lhs: Int, _ rhs: Int) throws(PostizError) -> Int {
        guard lhs >= 0, rhs >= 0 else {
            throw .storageFailure(redactedCode: "ledger_capacity_exceeded")
        }
        let (product, overflow) = lhs.multipliedReportingOverflow(by: rhs)
        guard !overflow else {
            throw .storageFailure(redactedCode: "ledger_capacity_exceeded")
        }
        return product
    }

    private static func fitsWithinMaxBytes(currentSize: Int, additional: Int, maxBytes: Int) -> Bool {
        guard currentSize >= 0, additional >= 0, maxBytes >= 0, currentSize <= maxBytes else {
            return false
        }
        return additional <= maxBytes - currentSize
    }

    private func outcomeHeadroom(for record: PostizReservationRecord, encodedCount: Int) throws(PostizError) -> Int {
        guard outcomeHeadroomBytes >= 0, outcomeHeadroomBytes <= maxBytes else {
            throw .storageFailure(redactedCode: "ledger_capacity_exceeded")
        }
        let receiptBytes = try Self.checkedMultiply(record.receipts.count, 512)
        let perRecordOverhead = try Self.checkedAdd(receiptBytes, 512)
        let estimatedFinal = try Self.checkedAdd(encodedCount, perRecordOverhead)
        let headroom = max(estimatedFinal, outcomeHeadroomBytes)
        guard headroom <= maxBytes else {
            throw .storageFailure(redactedCode: "ledger_capacity_exceeded")
        }
        return headroom
    }

    private func outstandingReservedHeadroom(from entries: [PostizReservationRecord], excludingID: String? = nil) throws(PostizError) -> Int {
        var total = 0
        for record in Self.latestRecords(from: entries) where record.hasReserved && record.reservationID != excludingID {
            let encoded = try Self.encodeRecord(record)
            let headroom = try outcomeHeadroom(for: record, encodedCount: encoded.count)
            total = try Self.checkedAdd(total, headroom)
            guard total <= maxBytes else {
                throw .storageFailure(redactedCode: "ledger_capacity_exceeded")
            }
        }
        return total
    }

    private func ensureCapacity(requiredBytes: Int, entries: [PostizReservationRecord]) throws(PostizError) {
        let currentSize = try currentFileSize()
        if Self.fitsWithinMaxBytes(currentSize: currentSize, additional: requiredBytes, maxBytes: maxBytes) { return }
        _ = try compactLocked(entries: entries)
        let compactedSize = try currentFileSize()
        guard Self.fitsWithinMaxBytes(currentSize: compactedSize, additional: requiredBytes, maxBytes: maxBytes) else {
            throw .storageFailure(redactedCode: "ledger_capacity_exceeded")
        }
    }

    private func compactLocked(entries: [PostizReservationRecord]) throws(PostizError) -> Int {
        let currentSize = try currentFileSize()
        let preserved = Self.latestRecords(from: entries)
        var compacted = Data()
        for record in preserved {
            compacted.append(try Self.encodeRecord(record))
        }
        guard compacted.count < currentSize else { return currentSize }
        let tempPath = url.path + ".compact.\(UUID().uuidString.lowercased()).tmp"
        let tmpFD = Darwin.open(tempPath, O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC, 0o600)
        guard tmpFD >= 0 else { throw .storageFailure(redactedCode: "ledger_compact_open_failed") }
        var shouldUnlink = true
        defer {
            Darwin.close(tmpFD)
            if shouldUnlink { _ = Darwin.unlink(tempPath) }
        }
        _ = fchmod(tmpFD, 0o600)
        try writeAllBytes(compacted, to: tmpFD)
        guard Darwin.fsync(tmpFD) == 0 else { throw .storageFailure(redactedCode: "ledger_fsync_failed") }
        guard Darwin.rename(tempPath, url.path) == 0 else { throw .storageFailure(redactedCode: "ledger_compact_rename_failed") }
        shouldUnlink = false
        syncParentDirectory()
        return compacted.count
    }

    private func appendEncoded(_ encoded: Data) throws(PostizError) {
        let fd = Darwin.open(url.path, O_WRONLY | O_CREAT | O_APPEND | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC, 0o600)
        guard fd >= 0 else { throw .storageFailure(redactedCode: "ledger_write_open_failed") }
        defer { Darwin.close(fd) }
        var statInfo = stat()
        guard Darwin.fstat(fd, &statInfo) == 0, (statInfo.st_mode & S_IFMT) == S_IFREG else {
            throw .storageFailure(redactedCode: "ledger_not_regular_file")
        }
        _ = fchmod(fd, 0o600)
        try writeAllBytes(encoded, to: fd)
        guard Darwin.fsync(fd) == 0 else { throw .storageFailure(redactedCode: "ledger_fsync_failed") }
    }
}

extension FilePostizLedgerStore {
    private func currentFileSize() throws(PostizError) -> Int {
        var statInfo = stat()
        if Darwin.lstat(url.path, &statInfo) != 0 {
            if errno == ENOENT { return 0 }
            throw .storageFailure(redactedCode: "ledger_stat_failed")
        }
        guard (statInfo.st_mode & S_IFMT) == S_IFREG else {
            throw .storageFailure(redactedCode: "ledger_not_regular_file")
        }
        guard statInfo.st_size >= 0, let size = Int(exactly: statInfo.st_size) else {
            throw .storageFailure(redactedCode: "ledger_too_large")
        }
        return size
    }

    private func ensureParentDirectory() throws(PostizError) {
        let parent = url.deletingLastPathComponent()
        var missing: [String] = []
        var cursor = parent
        var statInfo = stat()
        while Darwin.lstat(cursor.path, &statInfo) != 0 {
            guard errno == ENOENT else { throw .storageFailure(redactedCode: "ledger_dir_failed") }
            missing.append(cursor.path)
            let next = cursor.deletingLastPathComponent()
            if next.path == cursor.path { break }
            cursor = next
        }
        for path in missing.reversed() {
            if Darwin.mkdir(path, 0o700) == 0 {
                _ = Darwin.chmod(path, 0o700)
            } else if errno != EEXIST {
                throw .storageFailure(redactedCode: "ledger_dir_failed")
            }
        }
    }

    private func syncParentDirectory() {
        let dirFD = Darwin.open(url.deletingLastPathComponent().path, O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC)
        guard dirFD >= 0 else { return }
        _ = Darwin.fsync(dirFD)
        Darwin.close(dirFD)
    }

    private func withFileLock<T>(
        _ body: () throws(PostizError) -> T
    ) throws(PostizError) -> T {
        try ensureParentDirectory()
        let lockPath = url.path + ".lock"
        let lockFD = Darwin.open(lockPath, O_CREAT | O_RDWR | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC, 0o600)
        guard lockFD >= 0 else { throw .storageFailure(redactedCode: "ledger_lock_open_failed") }
        defer { Darwin.close(lockFD) }
        var statInfo = stat()
        guard Darwin.fstat(lockFD, &statInfo) == 0, (statInfo.st_mode & S_IFMT) == S_IFREG else {
            throw .storageFailure(redactedCode: "ledger_lock_not_regular_file")
        }
        guard flock(lockFD, LOCK_EX) == 0 else {
            throw .storageFailure(redactedCode: "ledger_lock_failed")
        }
        defer { _ = flock(lockFD, LOCK_UN) }
        return try body()
    }

    private func readAllBytes(fd: Int32) throws(PostizError) -> Data {
        var result = Data()
        var buffer = [UInt8](repeating: 0, count: 16_384)
        while true {
            let count = Darwin.read(fd, &buffer, buffer.count)
            if count > 0 {
                result.append(contentsOf: buffer[0 ..< count])
                guard result.count <= maxBytes else {
                    throw .storageFailure(redactedCode: "ledger_too_large")
                }
            } else if count == 0 {
                return result
            } else if errno == EINTR {
                continue
            } else {
                throw .storageFailure(redactedCode: "ledger_read_failed")
            }
        }
    }

    private func writeAllBytes(_ data: Data, to fd: Int32) throws(PostizError) {
        try data.withUnsafeBytes { raw throws(PostizError) in
            guard let base = raw.baseAddress else { return }
            var written = 0
            while written < data.count {
                let n = Darwin.write(fd, base.advanced(by: written), data.count - written)
                if n > 0 {
                    written += n
                } else if n < 0 && errno == EINTR {
                    continue
                } else {
                    throw .storageFailure(redactedCode: "ledger_write_failed")
                }
            }
        }
    }
}

public actor InMemoryPostizAuthorizedMediaStore: PostizAuthorizedMediaStore {
    private var artifacts: [String: PostizAuthorizedArtifact]

    public init(artifacts: [PostizAuthorizedArtifact] = []) {
        var map: [String: PostizAuthorizedArtifact] = [:]
        for item in artifacts {
            map[item.artifactID.lowercased()] = item
        }
        self.artifacts = map
    }

    public func register(_ artifact: PostizAuthorizedArtifact) {
        artifacts[artifact.artifactID.lowercased()] = artifact
    }

    public func resolveArtifact(artifactID: String, principalID: String) async throws(PostizError) -> PostizAuthorizedArtifact {
        let normalized = try PostizPayloadBuilder.validateArtifactID(artifactID)
        guard let found = artifacts[normalized] else {
            throw .artifactNotFound(artifactID: normalized)
        }
        guard found.ownerPrincipalID == principalID else {
            throw .artifactForbidden
        }
        return found
    }
}

public struct PostizMediaUploadInput: Sendable, Equatable {
    public let data: Data
    public let filename: String
    public let mimeType: String
    public let alt: String?
    public let verifyReadiness: Bool
    public let maxReadinessPolls: Int

    public init(
        data: Data,
        filename: String,
        mimeType: String,
        alt: String? = nil,
        verifyReadiness: Bool = true,
        maxReadinessPolls: Int = 3
    ) {
        self.data = data
        self.filename = filename
        self.mimeType = mimeType
        self.alt = alt
        self.verifyReadiness = verifyReadiness
        self.maxReadinessPolls = max(1, maxReadinessPolls)
    }
}

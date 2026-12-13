import CryptoKit
import Foundation

public enum DownloadJobStatus: String, Codable, Sendable, Equatable, CaseIterable {
    case pending
    case downloading
    case paused
    case verifying
    case completed
    case failed
}

public struct DownloadJobItem: Codable, Sendable, Equatable, Identifiable {
    public let id: String
    public let source: ModelRegistrySource
    public let repoId: String
    public let mirrorURL: String?
    public let selectedFiles: [String]
    public let destinationPath: String
    public var totalBytes: Int64 = 0
    public var downloadedBytes: Int64 = 0
    public var expectedSHA256: [String: String] = [:]
    public var status: DownloadJobStatus = .pending
    public var errorMessage: String? = nil
    public var createdAt: Double = Date().timeIntervalSince1970
    public var updatedAt: Double = Date().timeIntervalSince1970

    public var progressFraction: Double {
        guard totalBytes > 0 else { return status == .completed ? 1.0 : 0.0 }
        return min(1.0, max(0.0, Double(downloadedBytes) / Double(totalBytes)))
    }

    public var totalSizeHuman: String { BinarySizeFormatter.format(totalBytes) }

    public init(
        id: String = UUID().uuidString,
        source: ModelRegistrySource,
        repoId: String,
        destinationPath: String,
        mirrorURL: String? = nil,
        selectedFiles: [String] = []
    ) {
        self.id = id
        self.source = source
        self.repoId = repoId
        self.mirrorURL = mirrorURL
        self.selectedFiles = selectedFiles
        self.destinationPath = destinationPath
    }
}

public struct DownloadQueueState: Codable, Sendable, Equatable {
    public var jobs: [DownloadJobItem]

    public init(jobs: [DownloadJobItem] = []) {
        self.jobs = jobs
    }

    public mutating func enqueue(_ item: DownloadJobItem) {
        if let idx = jobs.firstIndex(where: { $0.id == item.id }) {
            jobs[idx] = item
        } else {
            jobs.append(item)
        }
    }

    @discardableResult
    public mutating func pause(id: String, now: Double) -> DownloadJobItem? {
        guard let idx = jobs.firstIndex(where: { $0.id == id }) else { return nil }
        switch jobs[idx].status {
        case .pending, .downloading:
            jobs[idx].status = .paused
            jobs[idx].updatedAt = now
        case .paused, .verifying, .completed, .failed:
            break
        }
        return jobs[idx]
    }

    @discardableResult
    public mutating func resume(id: String, now: Double) -> DownloadJobItem? {
        guard let idx = jobs.firstIndex(where: { $0.id == id }) else { return nil }
        switch jobs[idx].status {
        case .paused, .failed:
            jobs[idx].status = .pending
            jobs[idx].errorMessage = nil
            jobs[idx].updatedAt = now
        case .pending, .downloading, .verifying, .completed:
            break
        }
        return jobs[idx]
    }

    @discardableResult
    public mutating func markProgress(id: String, downloadedBytes: Int64, totalBytes: Int64, now: Double) -> DownloadJobItem? {
        guard let idx = jobs.firstIndex(where: { $0.id == id }) else { return nil }
        jobs[idx].status = .downloading
        jobs[idx].downloadedBytes = max(0, downloadedBytes)
        jobs[idx].totalBytes = max(jobs[idx].totalBytes, totalBytes)
        jobs[idx].updatedAt = now
        return jobs[idx]
    }

    @discardableResult
    public mutating func markCompleted(id: String, now: Double) -> DownloadJobItem? {
        guard let idx = jobs.firstIndex(where: { $0.id == id }) else { return nil }
        jobs[idx].status = .completed
        if jobs[idx].totalBytes > 0 { jobs[idx].downloadedBytes = jobs[idx].totalBytes }
        jobs[idx].errorMessage = nil
        jobs[idx].updatedAt = now
        return jobs[idx]
    }

    @discardableResult
    public mutating func markFailed(id: String, message: String, now: Double) -> DownloadJobItem? {
        guard let idx = jobs.firstIndex(where: { $0.id == id }) else { return nil }
        jobs[idx].status = .failed
        jobs[idx].errorMessage = message
        jobs[idx].updatedAt = now
        return jobs[idx]
    }

    @discardableResult
    public mutating func remove(id: String) -> Bool {
        let before = jobs.count
        jobs.removeAll { $0.id == id }
        return jobs.count < before
    }

    public mutating func recoverAfterRestart(now: Double) {
        for idx in jobs.indices {
            switch jobs[idx].status {
            case .downloading, .verifying:
                jobs[idx].status = .pending
                jobs[idx].updatedAt = now
            case .pending, .paused, .completed, .failed:
                break
            }
        }
    }
}

public enum DownloadVerificationError: Error, Sendable, Equatable, LocalizedError {
    case unreadableFile(String)
    case sha256Mismatch(expected: String, actual: String)
    case invalidExpectedDigest(String)

    public var errorDescription: String? {
        switch self {
        case .unreadableFile(let path):
            "Cannot read downloaded file for SHA-256 verification: \(path)"
        case .sha256Mismatch(let expected, let actual):
            "SHA-256 verification failed: expected \(expected), got \(actual)"
        case .invalidExpectedDigest(let digest):
            "Expected SHA-256 digest is not a valid 64-character hex string: \(digest)"
        }
    }
}

public actor DownloadQueueStore {
    public static var defaultURL: URL {
        FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent(".basalt/download-queue.json")
    }

    public let fileURL: URL
    private var state: DownloadQueueState

    public init(fileURL: URL = DownloadQueueStore.defaultURL, now: Double = Date().timeIntervalSince1970) {
        self.fileURL = fileURL
        var loaded = Self.readState(from: fileURL)
        loaded.recoverAfterRestart(now: now)
        self.state = loaded
    }

    public var jobs: [DownloadJobItem] { state.jobs }

    @discardableResult
    public func enqueue(_ item: DownloadJobItem) throws -> DownloadJobItem {
        state.enqueue(item)
        try persist()
        return item
    }

    @discardableResult
    public func pause(id: String, now: Double = Date().timeIntervalSince1970) throws -> DownloadJobItem? {
        let updated = state.pause(id: id, now: now)
        if updated != nil { try persist() }
        return updated
    }

    @discardableResult
    public func resume(id: String, now: Double = Date().timeIntervalSince1970) throws -> DownloadJobItem? {
        let updated = state.resume(id: id, now: now)
        if updated != nil { try persist() }
        return updated
    }

    @discardableResult
    public func markProgress(id: String, downloadedBytes: Int64, totalBytes: Int64, now: Double = Date().timeIntervalSince1970) throws -> DownloadJobItem? {
        let updated = state.markProgress(id: id, downloadedBytes: downloadedBytes, totalBytes: totalBytes, now: now)
        if updated != nil { try persist() }
        return updated
    }

    @discardableResult
    public func markCompleted(id: String, now: Double = Date().timeIntervalSince1970) throws -> DownloadJobItem? {
        let updated = state.markCompleted(id: id, now: now)
        if updated != nil { try persist() }
        return updated
    }

    @discardableResult
    public func markFailed(id: String, message: String, now: Double = Date().timeIntervalSince1970) throws -> DownloadJobItem? {
        let updated = state.markFailed(id: id, message: message, now: now)
        if updated != nil { try persist() }
        return updated
    }

    @discardableResult
    public func remove(id: String) throws -> Bool {
        let removed = state.remove(id: id)
        if removed { try persist() }
        return removed
    }

    public static func verifyFileSHA256(at url: URL, expectedHex: String) throws(DownloadVerificationError) -> String {
        let normalized = expectedHex.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        guard normalized.utf8.count == 64,
              normalized.utf8.allSatisfy({ (48 ... 57).contains($0) || (97 ... 102).contains($0) }) else {
            throw .invalidExpectedDigest(expectedHex)
        }
        let actual = try computeFileSHA256(at: url)
        guard actual == normalized else {
            throw .sha256Mismatch(expected: normalized, actual: actual)
        }
        return actual
    }

    public static func computeFileSHA256(at url: URL) throws(DownloadVerificationError) -> String {
        guard let handle = try? FileHandle(forReadingFrom: url) else {
            throw .unreadableFile(url.path)
        }
        defer { try? handle.close() }
        var hasher = SHA256()
        do {
            while let chunk = try handle.read(upToCount: 1 << 20), !chunk.isEmpty {
                hasher.update(data: chunk)
            }
        } catch {
            throw .unreadableFile(url.path)
        }
        return hasher.finalize().map { String(format: "%02x", $0) }.joined()
    }

    private func persist() throws {
        let dir = fileURL.deletingLastPathComponent()
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true, attributes: [.posixPermissions: 0o700])
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        let data = try encoder.encode(state)
        try ServerConfig.writeOwnerOnly(data, to: fileURL)
    }

    private static func readState(from url: URL) -> DownloadQueueState {
        guard FileManager.default.fileExists(atPath: url.path),
              let data = try? Data(contentsOf: url),
              let decoded = try? JSONDecoder().decode(DownloadQueueState.self, from: data) else {
            return DownloadQueueState()
        }
        return decoded
    }
}

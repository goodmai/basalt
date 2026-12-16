import CryptoKit
import Darwin
import Foundation
import Synchronization

public struct UpdateDownloadClient: Sendable {
    public var fetchData: @Sendable (URL, Int) async throws -> Data
    public var downloadFile: @Sendable (URL, URL, Int, @escaping @Sendable (Double) -> Void) async throws -> Void

    public init(
        fetchData: @escaping @Sendable (URL, Int) async throws -> Data,
        downloadFile: @escaping @Sendable (URL, URL, Int, @escaping @Sendable (Double) -> Void) async throws -> Void
    ) {
        self.fetchData = fetchData
        self.downloadFile = downloadFile
    }

    public static func live(
        session: URLSession? = nil,
        allowLocalFileURLs: Bool = false
    ) -> UpdateDownloadClient {
        UpdateDownloadClient(
            fetchData: { url, maxBytes in
                try await performFetchData(url: url, maxBytes: maxBytes, session: session, allowLocalFileURLs: allowLocalFileURLs)
            },
            downloadFile: { url, destination, maxBytes, onProgress in
                try await performDownloadFile(
                    url: url,
                    destination: destination,
                    maxBytes: maxBytes,
                    session: session,
                    allowLocalFileURLs: allowLocalFileURLs,
                    onProgress: onProgress
                )
            }
        )
    }

    private static func validateSourceURL(_ url: URL, allowLocalFileURLs: Bool) throws(SelfUpdateError) {
        if allowLocalFileURLs, url.isFileURL {
            return
        }
        guard ReleaseUpdateCheckCore.isTrustedAssetURL(url) else {
            throw .untrustedURL(url.absoluteString)
        }
    }

    private static func performFetchData(
        url: URL,
        maxBytes: Int,
        session: URLSession?,
        allowLocalFileURLs: Bool
    ) async throws -> Data {
        try validateSourceURL(url, allowLocalFileURLs: allowLocalFileURLs)
        if allowLocalFileURLs, url.isFileURL {
            guard let data = ReleaseUpdateCheckCore.readRegularFile(at: url, maxBytes: maxBytes) else {
                throw SelfUpdateError.downloadFailed("could not read \(url.path)")
            }
            return data
        }
        var ownedSession: URLSession?
        defer { ownedSession?.finishTasksAndInvalidate() }
        let activeSession: URLSession
        if let session {
            activeSession = session
        } else {
            let created = makeGuardedSession()
            ownedSession = created
            activeSession = created
        }
        var request = URLRequest(url: url)
        request.timeoutInterval = 30
        request.cachePolicy = .reloadIgnoringLocalCacheData
        let (data, response) = try await activeSession.data(for: request)
        guard let http = response as? HTTPURLResponse, (200 ..< 300).contains(http.statusCode) else {
            throw SelfUpdateError.downloadFailed("HTTP status \((response as? HTTPURLResponse)?.statusCode ?? -1)")
        }
        if let finalURL = response.url {
            try validateSourceURL(finalURL, allowLocalFileURLs: allowLocalFileURLs)
        }
        guard data.count <= maxBytes else {
            throw SelfUpdateError.downloadTooLarge(data.count)
        }
        return data
    }

    private static func performDownloadFile(
        url: URL,
        destination: URL,
        maxBytes: Int,
        session: URLSession?,
        allowLocalFileURLs: Bool,
        onProgress: @escaping @Sendable (Double) -> Void
    ) async throws {
        try validateSourceURL(url, allowLocalFileURLs: allowLocalFileURLs)
        if allowLocalFileURLs, url.isFileURL {
            try copyLocalFile(from: url, to: destination, maxBytes: maxBytes, onProgress: onProgress)
            return
        }
        var ownedSession: URLSession?
        defer { ownedSession?.finishTasksAndInvalidate() }
        let activeSession: URLSession
        if let session {
            activeSession = session
        } else {
            let created = makeGuardedSession()
            ownedSession = created
            activeSession = created
        }
        var request = URLRequest(url: url)
        request.timeoutInterval = 120
        request.cachePolicy = .reloadIgnoringLocalCacheData
        let (bytes, response) = try await activeSession.bytes(for: request)
        guard let http = response as? HTTPURLResponse, (200 ..< 300).contains(http.statusCode) else {
            throw SelfUpdateError.downloadFailed("HTTP status \((response as? HTTPURLResponse)?.statusCode ?? -1)")
        }
        if let finalURL = response.url {
            try validateSourceURL(finalURL, allowLocalFileURLs: allowLocalFileURLs)
        }
        let expectedLength = response.expectedContentLength
        if expectedLength > 0, expectedLength > Int64(maxBytes) {
            throw SelfUpdateError.downloadTooLarge(Int(clamping: expectedLength))
        }
        try await streamBytes(bytes, expectedLength: expectedLength, destination: destination, maxBytes: maxBytes, onProgress: onProgress)
    }

    private static func copyLocalFile(
        from source: URL,
        to destination: URL,
        maxBytes: Int,
        onProgress: @Sendable (Double) -> Void
    ) throws {
        let resolved = source.resolvingSymlinksInPath()
        let reader = try FileHandle(forReadingFrom: resolved)
        defer { try? reader.close() }
        FileManager.default.createFile(atPath: destination.path, contents: nil, attributes: [.posixPermissions: 0o600])
        let writer = try FileHandle(forWritingTo: destination)
        defer { try? writer.close() }
        let attrs = try FileManager.default.attributesOfItem(atPath: resolved.path)
        let total = (attrs[.size] as? NSNumber)?.intValue ?? 0
        guard total <= maxBytes else { throw SelfUpdateError.downloadTooLarge(total) }
        var written = 0
        while true {
            let chunk = try reader.read(upToCount: 65_536) ?? Data()
            if chunk.isEmpty { break }
            written += chunk.count
            guard written <= maxBytes else { throw SelfUpdateError.downloadTooLarge(written) }
            try writer.write(contentsOf: chunk)
            if total > 0 { onProgress(min(1.0, Double(written) / Double(total))) }
        }
        onProgress(1.0)
    }

    private static func streamBytes(
        _ bytes: URLSession.AsyncBytes,
        expectedLength: Int64,
        destination: URL,
        maxBytes: Int,
        onProgress: @Sendable (Double) -> Void
    ) async throws {
        FileManager.default.createFile(atPath: destination.path, contents: nil, attributes: [.posixPermissions: 0o600])
        let writer = try FileHandle(forWritingTo: destination)
        defer { try? writer.close() }
        var buffer = Data()
        buffer.reserveCapacity(65_536)
        var total = 0
        var lastReported = -1.0
        for try await byte in bytes {
            try Task.checkCancellation()
            total += 1
            guard total <= maxBytes else { throw SelfUpdateError.downloadTooLarge(total) }
            buffer.append(byte)
            if buffer.count >= 65_536 {
                try writer.write(contentsOf: buffer)
                buffer.removeAll(keepingCapacity: true)
                lastReported = reportProgressIfNeeded(total: total, expected: expectedLength, last: lastReported, emit: onProgress)
            }
        }
        if !buffer.isEmpty {
            try writer.write(contentsOf: buffer)
        }
        onProgress(1.0)
    }

    private static func reportProgressIfNeeded(
        total: Int,
        expected: Int64,
        last: Double,
        emit: @Sendable (Double) -> Void
    ) -> Double {
        guard expected > 0 else { return last }
        let fraction = min(1.0, Double(total) / Double(expected))
        if fraction - last >= 0.02 {
            emit(fraction)
            return fraction
        }
        return last
    }

    private static func makeGuardedSession() -> URLSession {
        let config = URLSessionConfiguration.ephemeral
        config.httpShouldSetCookies = false
        return URLSession(configuration: config, delegate: RedirectGuardDelegate(), delegateQueue: nil)
    }
}

private final class RedirectGuardDelegate: NSObject, URLSessionTaskDelegate, Sendable {
    func urlSession(
        _ session: URLSession,
        task: URLSessionTask,
        willPerformHTTPRedirection response: HTTPURLResponse,
        newRequest request: URLRequest,
        completionHandler: @escaping (URLRequest?) -> Void
    ) {
        guard let url = request.url, ReleaseUpdateCheckCore.isTrustedAssetURL(url) else {
            completionHandler(nil)
            return
        }
        completionHandler(request)
    }
}

public struct SelfUpdateLock: ~Copyable, Sendable {
    private let url: URL

    private init(url: URL) {
        self.url = url
    }

    public static func withLock<T: Sendable>(
        at url: URL = SelfUpdateCore.defaultLockURL,
        operation: () async throws -> T
    ) async throws -> T {
        let lock = try acquire(at: url)
        do {
            let result = try await operation()
            lock.release()
            return result
        } catch {
            lock.release()
            throw error
        }
    }

    public static func acquire(at url: URL = SelfUpdateCore.defaultLockURL) throws(SelfUpdateError) -> SelfUpdateLock {
        let fm = FileManager.default
        let parent = url.deletingLastPathComponent()
        do {
            try fm.createDirectory(at: parent, withIntermediateDirectories: true, attributes: [.posixPermissions: 0o700])
        } catch {
            throw .installFailed("cannot create lock directory parent: \(error.localizedDescription)")
        }
        for _ in 0 ..< 2 {
            if Darwin.mkdir(url.path, 0o700) == 0 {
                let ownerData = Data("\(ProcessInfo.processInfo.processIdentifier)\n".utf8)
                let ownerURL = url.appending(path: "owner")
                try? ownerData.write(to: ownerURL, options: .atomic)
                try? fm.setAttributes([.posixPermissions: 0o600], ofItemAtPath: ownerURL.path)
                return SelfUpdateLock(url: url)
            }
            let code = errno
            if code != EEXIST {
                throw .installFailed("mkdir lock failed with errno \(code)")
            }
            guard isStaleLock(at: url) else {
                throw .lockBusy
            }
            try? fm.removeItem(at: url)
        }
        throw .lockBusy
    }

    public consuming func release() {
        try? FileManager.default.removeItem(at: url)
    }

    private static func isStaleLock(at url: URL) -> Bool {
        let ownerURL = url.appending(path: "owner")
        if let data = ReleaseUpdateCheckCore.readRegularFile(at: ownerURL, maxBytes: 64),
           let text = String(data: data, encoding: .utf8)?
               .trimmingCharacters(in: .whitespacesAndNewlines),
           let pid = Int32(text),
           pid > 0 {
            if Darwin.kill(pid, 0) == 0 { return false }
            return errno == ESRCH
        }
        var st = Darwin.stat()
        guard Darwin.lstat(url.path, &st) == 0 else {
            return false
        }
        let modified = Date(timeIntervalSince1970: TimeInterval(st.st_mtimespec.tv_sec))
        return Date().timeIntervalSince(modified) > 30
    }
}

enum SelfUpdateSubprocess {
    struct Result: Sendable {
        var exitCode: Int32
        var stdout: String
        var stderr: String
    }

    static func scrubbedEnvironment() -> [String: String] {
        ["PATH": "/usr/bin:/bin:/usr/sbin:/sbin", "LC_ALL": "C"]
    }

    static func run(
        executable: String,
        arguments: [String],
        timeout: Duration = .seconds(30),
        maxOutputBytes: Int = 2 * 1024 * 1024
    ) async throws(SelfUpdateError) -> Result {
        let fm = FileManager.default
        let tempDir = fm.temporaryDirectory.appending(path: "basalt-subproc-\(UUID().uuidString)")
        do {
            try fm.createDirectory(at: tempDir, withIntermediateDirectories: true, attributes: [.posixPermissions: 0o700])
        } catch {
            throw .installFailed("cannot create subprocess temp dir: \(error.localizedDescription)")
        }
        defer { try? fm.removeItem(at: tempDir) }
        let outURL = tempDir.appending(path: "stdout")
        let errURL = tempDir.appending(path: "stderr")
        fm.createFile(atPath: outURL.path, contents: nil, attributes: [.posixPermissions: 0o600])
        fm.createFile(atPath: errURL.path, contents: nil, attributes: [.posixPermissions: 0o600])
        guard let outHandle = try? FileHandle(forWritingTo: outURL),
              let errHandle = try? FileHandle(forWritingTo: errURL) else {
            throw .installFailed("cannot open subprocess output files")
        }
        defer {
            try? outHandle.close()
            try? errHandle.close()
        }
        let process = Process()
        process.executableURL = URL(fileURLWithPath: executable)
        process.arguments = arguments
        process.environment = scrubbedEnvironment()
        process.standardInput = FileHandle.nullDevice
        process.standardOutput = outHandle
        process.standardError = errHandle

        let code = try await executeProcess(process, timeout: timeout)
        let stdoutData = ReleaseUpdateCheckCore.readRegularFile(at: outURL, maxBytes: maxOutputBytes) ?? Data()
        let stderrData = ReleaseUpdateCheckCore.readRegularFile(at: errURL, maxBytes: maxOutputBytes) ?? Data()
        return Result(
            exitCode: code,
            stdout: String(decoding: stdoutData, as: UTF8.self),
            stderr: String(decoding: stderrData, as: UTF8.self)
        )
    }

    private static func executeProcess(_ process: Process, timeout: Duration) async throws(SelfUpdateError) -> Int32 {
        let continuationBox = Mutex<CheckedContinuation<Int32, Never>?>(nil)
        process.terminationHandler = { finished in
            let cont = continuationBox.withLock { slot -> CheckedContinuation<Int32, Never>? in
                defer { slot = nil }
                return slot
            }
            cont?.resume(returning: finished.terminationStatus)
        }
        do {
            try process.run()
        } catch {
            throw .installFailed("failed to launch \(process.executableURL?.path ?? "process"): \(error.localizedDescription)")
        }
        let pid = process.processIdentifier
        let status = await withTaskCancellationHandler {
            await withTaskGroup(of: Int32?.self) { group in
                group.addTask {
                    await withCheckedContinuation { continuation in
                        let alreadyExited = continuationBox.withLock { slot -> Bool in
                            if !process.isRunning { return true }
                            slot = continuation
                            return false
                        }
                        if alreadyExited {
                            continuation.resume(returning: process.terminationStatus)
                        }
                    }
                }
                group.addTask {
                    try? await ContinuousClock().sleep(for: timeout)
                    terminateEscalating(pid: pid)
                    return nil
                }
                for await value in group {
                    if let code = value {
                        group.cancelAll()
                        return code
                    }
                }
                return process.terminationStatus
            }
        } onCancel: {
            terminateEscalating(pid: pid)
        }
        return status
    }

    private static func terminateEscalating(pid: Int32) {
        guard pid > 0 else { return }
        _ = Darwin.kill(pid, SIGTERM)
        _ = Darwin.kill(pid, SIGKILL)
    }
}

extension SelfUpdateCore {
    public static func sha256Hex(ofFileAt url: URL) throws(SelfUpdateError) -> String {
        let fd = Darwin.open(url.path, O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC)
        guard fd >= 0 else {
            throw .verificationFailed("cannot open \(url.path) for hashing")
        }
        defer { Darwin.close(fd) }
        var st = stat()
        guard Darwin.fstat(fd, &st) == 0, (st.st_mode & S_IFMT) == S_IFREG else {
            throw .verificationFailed("not a regular file: \(url.path)")
        }
        let handle = FileHandle(fileDescriptor: fd, closeOnDealloc: false)
        var hasher = SHA256()
        while true {
            let chunk: Data
            do {
                chunk = try handle.read(upToCount: 65_536) ?? Data()
            } catch {
                throw .verificationFailed("read error while hashing \(url.path): \(error.localizedDescription)")
            }
            if chunk.isEmpty { break }
            hasher.update(data: chunk)
        }
        return hasher.finalize().map { String(format: "%02x", $0) }.joined()
    }
}

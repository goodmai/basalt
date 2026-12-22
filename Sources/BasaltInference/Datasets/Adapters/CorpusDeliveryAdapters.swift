import BasaltCore
import Foundation
import Synchronization

public struct CorpusTransferLimits: Sendable, Codable, Equatable {
    public let maxTransferBytes: Int
    public let maxExpandedBytes: Int
    public let maxArchiveEntries: Int
    public let maxNestingDepth: Int
    public let maxExpansionRatio: Double

    public static let hardMaxNestingDepth = 2

    public static let `default` = CorpusTransferLimits(
        maxTransferBytes: 8 * 1024 * 1024,
        maxExpandedBytes: 16 * 1024 * 1024,
        maxArchiveEntries: 1024,
        maxNestingDepth: 2,
        maxExpansionRatio: 16.0
    )

    public init(
        maxTransferBytes: Int = 8 * 1024 * 1024,
        maxExpandedBytes: Int = 16 * 1024 * 1024,
        maxArchiveEntries: Int = 1024,
        maxNestingDepth: Int = 2,
        maxExpansionRatio: Double = 16.0
    ) {
        self.maxTransferBytes = max(1, maxTransferBytes)
        self.maxExpandedBytes = max(1, maxExpandedBytes)
        self.maxArchiveEntries = max(1, maxArchiveEntries)
        self.maxNestingDepth = max(0, min(maxNestingDepth, Self.hardMaxNestingDepth))
        self.maxExpansionRatio = max(1.0, maxExpansionRatio)
    }
}

public struct CorpusStreamResponse: Sendable, Equatable {
    public let statusCode: Int
    public let finalURL: URL?
    public let data: Data

    public init(statusCode: Int, finalURL: URL?, data: Data) {
        self.statusCode = statusCode
        self.finalURL = finalURL
        self.data = data
    }
}

public protocol CorpusByteStreamTransport: Sendable {
    func stream(
        _ request: URLRequest,
        limits: CorpusTransferLimits,
        allowedHosts: Set<String>?
    ) async throws(BasaltError) -> CorpusStreamResponse
}

public enum CorpusSSRFGuard {
    public static func validate(
        _ url: URL,
        allowedHosts: Set<String>? = nil
    ) throws(BasaltError) {
        let raw = url.absoluteString.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !raw.isEmpty, !raw.contains("\0") else {
            throw .invalidRequestStructure(details: "ssrf_malformed_url")
        }
        guard let scheme = url.scheme?.lowercased(), scheme == "https" else {
            throw .invalidRequestStructure(details: "ssrf_scheme_disallowed:\(url.scheme ?? "none")")
        }
        guard let rawHost = url.host?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased(),
              !rawHost.isEmpty else {
            throw .invalidRequestStructure(details: "ssrf_missing_host")
        }
        if MultimodalURLGuard.isPrivateOrLoopbackHost(rawHost) {
            throw .invalidRequestStructure(details: "ssrf_private_host:\(rawHost)")
        }
        if let allowedHosts, !allowedHosts.isEmpty {
            let normalized = Set(allowedHosts.map { $0.lowercased() })
            guard normalized.contains(rawHost) else {
                throw .invalidRequestStructure(details: "ssrf_host_not_allowlisted:\(rawHost)")
            }
        }
    }

    public static func validateRedirect(
        from original: URL?,
        to target: URL,
        allowedHosts: Set<String>? = nil
    ) throws(BasaltError) {
        do throws(BasaltError) {
            try validate(target, allowedHosts: allowedHosts)
        } catch {
            throw .invalidRequestStructure(details: "ssrf_redirect_blocked:\(error.localizedDescription)")
        }
        if let originalHost = original?.host?.lowercased(),
           let targetHost = target.host?.lowercased(),
           originalHost != targetHost,
           allowedHosts == nil {
            guard !MultimodalURLGuard.isPrivateOrLoopbackHost(targetHost) else {
                throw .invalidRequestStructure(details: "ssrf_redirect_blocked:\(targetHost)")
            }
        }
    }
}

public final class CorpusSSRFRedirectDelegate: NSObject, URLSessionTaskDelegate, Sendable {
    private let allowedHosts: Set<String>?
    private let rejection = Mutex<BasaltError?>(nil)

    public init(allowedHosts: Set<String>? = nil) {
        self.allowedHosts = allowedHosts
    }

    public func takeRejection() -> BasaltError? {
        rejection.withLock { value in
            defer { value = nil }
            return value
        }
    }

    public func urlSession(
        _ session: URLSession,
        task: URLSessionTask,
        willPerformHTTPRedirection response: HTTPURLResponse,
        newRequest request: URLRequest,
        completionHandler: @escaping (URLRequest?) -> Void
    ) {
        guard let targetURL = request.url else {
            recordRejection(.invalidRequestStructure(details: "ssrf_redirect_blocked:missing_url"))
            completionHandler(nil)
            return
        }
        do throws(BasaltError) {
            try CorpusSSRFGuard.validateRedirect(
                from: task.originalRequest?.url,
                to: targetURL,
                allowedHosts: allowedHosts
            )
            var sanitized = request
            if task.originalRequest?.url?.host?.lowercased() != targetURL.host?.lowercased() {
                sanitized.setValue(nil, forHTTPHeaderField: "Authorization")
            }
            completionHandler(sanitized)
        } catch {
            recordRejection(error)
            completionHandler(nil)
        }
    }

    private func recordRejection(_ error: BasaltError) {
        rejection.withLock { slot in
            if slot == nil { slot = error }
        }
    }
}

public struct BoundedCorpusStreamTransport: CorpusByteStreamTransport {
    private let session: URLSession

    public init(session: URLSession? = nil) {
        if let session {
            self.session = session
        } else {
            let config = URLSessionConfiguration.ephemeral
            config.httpShouldSetCookies = false
            config.requestCachePolicy = .reloadIgnoringLocalCacheData
            self.session = URLSession(configuration: config)
        }
    }

    public func stream(
        _ request: URLRequest,
        limits: CorpusTransferLimits = .default,
        allowedHosts: Set<String>? = nil
    ) async throws(BasaltError) -> CorpusStreamResponse {
        guard let requestURL = request.url else {
            throw .invalidRequestStructure(details: "ssrf_missing_url")
        }
        try CorpusSSRFGuard.validate(requestURL, allowedHosts: allowedHosts)
        let delegate = CorpusSSRFRedirectDelegate(allowedHosts: allowedHosts)
        let bytes: URLSession.AsyncBytes
        let response: URLResponse
        do {
            (bytes, response) = try await session.bytes(for: request, delegate: delegate)
        } catch is CancellationError {
            throw .cancelled
        } catch {
            if let ssrf = delegate.takeRejection() { throw ssrf }
            throw .inferenceError("corpus stream request failed: \(error.localizedDescription)")
        }
        let task = bytes.task
        defer { task.cancel() }
        if let ssrf = delegate.takeRejection() {
            throw ssrf
        }
        guard let http = response as? HTTPURLResponse else {
            throw .inferenceError("corpus transport returned non-HTTP response")
        }
        if let finalURL = http.url {
            try CorpusSSRFGuard.validate(finalURL, allowedHosts: allowedHosts)
        }
        if (300 ..< 400).contains(http.statusCode) {
            throw .invalidRequestStructure(details: "ssrf_redirect_blocked:status_\(http.statusCode)")
        }
        if http.expectedContentLength > 0, http.expectedContentLength > Int64(limits.maxTransferBytes) {
            throw .contextLengthExceeded(
                maxTokens: limits.maxTransferBytes,
                requested: Int(clamping: http.expectedContentLength)
            )
        }
        let body = try await Self.readBoundedBytes(bytes, task: task, maxTransferBytes: limits.maxTransferBytes)
        return CorpusStreamResponse(statusCode: http.statusCode, finalURL: http.url, data: body)
    }

    public static func readBoundedChunks<S: AsyncSequence>(
        _ chunks: S,
        maxTransferBytes: Int
    ) async throws(BasaltError) -> Data where S.Element == Data {
        var buffer = Data()
        do {
            for try await chunk in chunks {
                try Task.checkCancellation()
                let nextSize = buffer.count + chunk.count
                guard nextSize <= maxTransferBytes else {
                    throw BasaltError.contextLengthExceeded(maxTokens: maxTransferBytes, requested: nextSize)
                }
                buffer.append(chunk)
            }
        } catch let basalt as BasaltError {
            throw basalt
        } catch is CancellationError {
            throw .cancelled
        } catch {
            throw .inferenceError("corpus stream chunk read failed: \(error.localizedDescription)")
        }
        return buffer
    }

    private static func readBoundedBytes(
        _ bytes: URLSession.AsyncBytes,
        task: URLSessionTask,
        maxTransferBytes: Int
    ) async throws(BasaltError) -> Data {
        var buffer = Data()
        buffer.reserveCapacity(min(maxTransferBytes, 65_536))
        var seenInStride = 0
        do {
            for try await byte in bytes {
                seenInStride += 1
                if seenInStride >= 4096 {
                    try Task.checkCancellation()
                    seenInStride = 0
                }
                if buffer.count >= maxTransferBytes {
                    task.cancel()
                    throw BasaltError.contextLengthExceeded(
                        maxTokens: maxTransferBytes,
                        requested: buffer.count + 1
                    )
                }
                buffer.append(byte)
            }
            try Task.checkCancellation()
        } catch let basalt as BasaltError {
            task.cancel()
            throw basalt
        } catch is CancellationError {
            task.cancel()
            throw .cancelled
        } catch {
            task.cancel()
            throw .inferenceError("corpus stream read failed: \(error.localizedDescription)")
        }
        return buffer
    }
}

public struct ExpandedArchiveEntry: Sendable, Equatable {
    public let path: String
    public let data: Data
    public let depth: Int

    public init(path: String, data: Data, depth: Int) {
        self.path = path
        self.data = data
        self.depth = depth
    }
}

public enum BoundedArchiveExpander {
    private static let tarBlockSize = 512

    public static func expandTAR(
        _ archiveData: Data,
        limits: CorpusTransferLimits = .default,
        compressedSourceBytes: Int? = nil
    ) throws(BasaltError) -> [ExpandedArchiveEntry] {
        guard archiveData.count <= limits.maxTransferBytes else {
            throw .contextLengthExceeded(maxTokens: limits.maxTransferBytes, requested: archiveData.count)
        }
        var state = ExpansionState(
            compressedBase: max(1, compressedSourceBytes ?? archiveData.count),
            limits: limits
        )
        try expandTARRecursive(archiveData, depth: 1, state: &state)
        return state.entries
    }

    private struct ExpansionState {
        let compressedBase: Int
        let limits: CorpusTransferLimits
        var totalExpandedBytes = 0
        var totalEntries = 0
        var entries: [ExpandedArchiveEntry] = []
    }

    private static func expandTARRecursive(
        _ data: Data,
        depth: Int,
        state: inout ExpansionState
    ) throws(BasaltError) {
        guard depth <= min(state.limits.maxNestingDepth, CorpusTransferLimits.hardMaxNestingDepth) else {
            throw .contextLengthExceeded(maxTokens: state.limits.maxNestingDepth, requested: depth)
        }
        var offset = 0
        while offset + tarBlockSize <= data.count {
            do { try Task.checkCancellation() } catch { throw .cancelled }
            let header = data[offset ..< offset + tarBlockSize]
            if header.allSatisfy({ $0 == 0 }) { break }
            let meta = try parseHeader(header)
            offset += tarBlockSize
            guard offset + meta.size <= data.count else {
                throw .invalidRequestStructure(details: "archive_truncated_entry:\(meta.name)")
            }
            let payload = Data(data[offset ..< offset + meta.size])
            let padded = ((meta.size + tarBlockSize - 1) / tarBlockSize) * tarBlockSize
            offset += padded
            try recordEntry(name: meta.name, payload: payload, depth: depth, state: &state)
        }
    }

    private static func recordEntry(
        name: String,
        payload: Data,
        depth: Int,
        state: inout ExpansionState
    ) throws(BasaltError) {
        state.totalEntries += 1
        guard state.totalEntries <= state.limits.maxArchiveEntries else {
            throw .contextLengthExceeded(maxTokens: state.limits.maxArchiveEntries, requested: state.totalEntries)
        }
        state.totalExpandedBytes += payload.count
        guard state.totalExpandedBytes <= state.limits.maxExpandedBytes else {
            throw .contextLengthExceeded(maxTokens: state.limits.maxExpandedBytes, requested: state.totalExpandedBytes)
        }
        let ratio = Double(state.totalExpandedBytes) / Double(state.compressedBase)
        guard ratio <= state.limits.maxExpansionRatio else {
            throw .contextLengthExceeded(
                maxTokens: Int(Double(state.compressedBase) * state.limits.maxExpansionRatio),
                requested: state.totalExpandedBytes
            )
        }
        if name.lowercased().hasSuffix(".tar") {
            try expandTARRecursive(payload, depth: depth + 1, state: &state)
        } else {
            state.entries.append(ExpandedArchiveEntry(path: name, data: payload, depth: depth))
        }
    }

    private static func parseHeader(_ header: Data.SubSequence) throws(BasaltError) -> (name: String, size: Int) {
        let bytes = Array(header)
        let typeflag = bytes[156]
        if typeflag == UInt8(ascii: "1") || typeflag == UInt8(ascii: "2") {
            throw .invalidRequestStructure(details: "archive_symlink_rejected")
        }
        let name = decodeNullTerminated(bytes[0 ..< 100])
        guard !name.isEmpty, !name.hasPrefix("/"), !name.split(separator: "/").contains("..") else {
            throw .invalidRequestStructure(details: "archive_unsafe_path:\(name)")
        }
        let sizeText = decodeNullTerminated(bytes[124 ..< 136]).trimmingCharacters(in: .whitespaces)
        let size = Int(sizeText, radix: 8) ?? -1
        guard size >= 0 else {
            throw .invalidRequestStructure(details: "archive_invalid_size:\(name)")
        }
        return (name, size)
    }

    private static func decodeNullTerminated(_ slice: ArraySlice<UInt8>) -> String {
        let prefix = slice.prefix { $0 != 0 }
        return String(decoding: prefix, as: UTF8.self)
    }
}

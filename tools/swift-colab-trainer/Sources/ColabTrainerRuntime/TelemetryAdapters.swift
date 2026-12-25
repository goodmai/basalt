import ColabTrainerCore
import Foundation
import Synchronization
#if canImport(Darwin)
import Darwin
#elseif canImport(Glibc)
import Glibc
#elseif canImport(Musl)
import Musl
#endif
#if canImport(FoundationNetworking)
import FoundationNetworking
#endif

public enum TelemetryDeliveryResult: Sendable, Equatable {
    case delivered(TelemetryIdentity)
    case skippedNoEndpoint
}

public struct SystemAndNvidiaCollector: TelemetryCollectorAdapter {
    public let name: String
    private let probeNvidia: Bool

    public init(probeNvidia: Bool) {
        self.probeNvidia = probeNvidia
        self.name = probeNvidia ? "nvidia-smi" : "sys-fallback"
    }

    public func sample(directory: String) async -> ResourceSnapshot {
        let freeGB = AtomicFileOps.freeDiskGB(at: directory)
        guard probeNvidia, FileManager.default.isExecutableFile(atPath: "/usr/bin/nvidia-smi") else {
            return ResourceSnapshot(freeDiskGB: freeGB)
        }
        let args = ["--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu", "--format=csv,noheader,nounits"]
        guard let res = try? BoundedSubprocess.run(executable: "/usr/bin/nvidia-smi", arguments: args, timeoutSeconds: 5.0, maxOutputBytes: 4_096), res.exitCode == 0 else {
            return ResourceSnapshot(freeDiskGB: freeGB)
        }
        let line = String(decoding: res.stdout, as: UTF8.self).split(whereSeparator: \.isNewline).first ?? ""
        let fields = line.split(separator: ",").map { $0.trimmingCharacters(in: .whitespaces) }
        guard fields.count == 5 else { return ResourceSnapshot(freeDiskGB: freeGB) }
        let gpu = GPUResourceMetrics(name: fields[0], utilPercent: Double(fields[1]), memUsedMB: Double(fields[2]), memTotalMB: Double(fields[3]), tempC: Double(fields[4]))
        return ResourceSnapshot(gpu: gpu, freeDiskGB: freeGB)
    }
}

public struct NullTelemetrySink: HostTelemetrySinkAdapter {
    public let name = "null-dry-run"
    public init() {}
    public func emit(_ envelope: TelemetryEnvelope) async throws {}
    public func flush(timeoutSeconds: Double) async throws {}
}

public actor DurableJSONLSpoolSink: HostTelemetrySinkAdapter {
    public nonisolated let name = "jsonl-spool"
    private let spoolURL: URL
    private let maxSpoolBytes: Int
    private var buffer: [Data] = []
    private var totalBytes: Int = 0

    public init(spoolPath: String, maxSpoolBytes: Int) {
        self.spoolURL = URL(fileURLWithPath: spoolPath)
        self.maxSpoolBytes = maxSpoolBytes
        let loaded = Self.loadExistingLines(from: self.spoolURL, maxSpoolBytes: maxSpoolBytes)
        self.buffer = loaded.lines
        self.totalBytes = loaded.totalBytes
    }

    public func emit(_ envelope: TelemetryEnvelope) async throws {
        var line = try makeTelemetryEncoder().encode(envelope)
        line.append(0x0A)
        guard line.count <= maxSpoolBytes else {
            throw ColabTrainerError.spoolLimitExceeded("single telemetry line exceeds maxSpoolBytes")
        }
        while totalBytes + line.count > maxSpoolBytes && !buffer.isEmpty {
            totalBytes -= buffer.removeFirst().count
        }
        buffer.append(line)
        totalBytes += line.count
        try persistLocked()
    }

    public func flush(timeoutSeconds: Double) async throws { try persistLocked() }

    public func drainAll() -> [TelemetryEnvelope] {
        let decoder = makeTelemetryDecoder()
        return buffer.compactMap { try? decoder.decode(TelemetryEnvelope.self, from: $0) }
    }

    public func acknowledgeExact(_ id: TelemetryIdentity) async throws {
        let decoder = makeTelemetryDecoder()
        buffer = buffer.filter { line in
            guard let env = try? decoder.decode(TelemetryEnvelope.self, from: line) else { return false }
            return env.identity != id
        }
        totalBytes = buffer.reduce(0) { $0 + $1.count }
        try persistLocked()
    }

    private func persistLocked() throws {
        var combined = Data()
        combined.reserveCapacity(totalBytes)
        for line in buffer { combined.append(line) }
        try AtomicFileOps.writeAtomic(data: combined, to: spoolURL)
    }

    private static func loadExistingLines(from url: URL, maxSpoolBytes: Int) -> (lines: [Data], totalBytes: Int) {
        guard maxSpoolBytes > 0 else { return ([], 0) }
        let fd = open(url.path, O_RDONLY | O_NOFOLLOW | O_NONBLOCK)
        guard fd >= 0 else { return ([], 0) }
        defer { _ = close(fd) }
        var st = stat()
        guard fstat(fd, &st) == 0, (st.st_mode & S_IFMT) == S_IFREG, st.st_size > 0 else { return ([], 0) }
        let fileSize = UInt64(st.st_size)
        let cap = UInt64(maxSpoolBytes)
        let truncatedHead = fileSize > cap
        let readOffset = truncatedHead ? fileSize - cap - 1 : 0
        let readCount = truncatedHead ? maxSpoolBytes + 1 : maxSpoolBytes
        let raw = readBytes(fd: fd, offset: off_t(readOffset), count: readCount)
        guard !raw.isEmpty else { return ([], 0) }
        let slice: Data
        if truncatedHead {
            guard let firstNewline = raw.firstIndex(of: 0x0A) else { return ([], 0) }
            slice = Data(raw.suffix(from: raw.index(after: firstNewline)))
        } else {
            slice = raw
        }
        return parseValidLines(from: slice, maxSpoolBytes: maxSpoolBytes)
    }

    private static func readBytes(fd: Int32, offset: off_t, count: Int) -> Data {
        guard lseek(fd, offset, SEEK_SET) >= 0 else { return Data() }
        var raw = Data()
        var chunk = [UInt8](repeating: 0, count: 16_384)
        while raw.count < count {
            let n = read(fd, &chunk, min(chunk.count, count - raw.count))
            if n > 0 { raw.append(contentsOf: chunk[0 ..< n]) } else if n < 0 && errno == EINTR { continue } else { break }
        }
        return raw
    }

    private static func parseValidLines(from slice: Data, maxSpoolBytes: Int) -> (lines: [Data], totalBytes: Int) {
        let decoder = makeTelemetryDecoder()
        var lines: [Data] = []
        var total = 0
        for part in slice.split(separator: 0x0A, omittingEmptySubsequences: true) {
            guard (try? decoder.decode(TelemetryEnvelope.self, from: Data(part))) != nil else { continue }
            var line = Data(part); line.append(0x0A)
            guard line.count <= maxSpoolBytes else { continue }
            while total + line.count > maxSpoolBytes && !lines.isEmpty { total -= lines.removeFirst().count }
            lines.append(line); total += line.count
        }
        return (lines, total)
    }
}

public actor HTTPPushTelemetrySink: HostTelemetrySinkAdapter {
    public nonisolated let name = "http-push"
    private let transport: HostTransportConfig
    private var breaker: CircuitBreakerState
    private let secretData: Data?

    public init(transport: HostTransportConfig, failureThreshold: Int = 3, cooldownSeconds: Double = 30.0) throws(ColabTrainerError) {
        self.transport = transport
        self.breaker = try CircuitBreakerState(failureThreshold: failureThreshold, cooldownSeconds: cooldownSeconds)
        if let raw = ProcessInfo.processInfo.environment[transport.hmacSecretEnvName], !raw.isEmpty {
            self.secretData = Data(raw.utf8)
        } else {
            if let endpoint = transport.endpointURL,
               let host = URL(string: endpoint)?.host,
               !(transport.allowInsecureLoopbackHTTP && HostTransportConfig.isLoopbackHost(host))
            {
                throw .invalidConfiguration("HMAC secret env '\(transport.hmacSecretEnvName)' is required for non-loopback telemetry endpoints")
            }
            self.secretData = nil
        }
    }

    public func emit(_ envelope: TelemetryEnvelope) async throws {
        _ = try await deliver(envelope, timeoutSeconds: transport.limits.timeoutSeconds)
    }

    public func deliver(_ envelope: TelemetryEnvelope, timeoutSeconds: Double) async throws -> TelemetryDeliveryResult {
        guard let rawURL = transport.endpointURL else { return .skippedNoEndpoint }
        try HostTransportConfig.validateEndpoint(rawURL, allowedHosts: transport.allowedHosts, allowLoopbackHTTP: transport.allowInsecureLoopbackHTTP)
        let now = Date().timeIntervalSince1970
        guard breaker.allowRequest(nowSeconds: now) else { throw ColabTrainerError.transportFailed("circuit breaker open for telemetry endpoint") }
        let body = try makeTelemetryEncoder().encode(envelope)
        guard body.count <= transport.limits.maxBatchBytes else {
            throw ColabTrainerError.spoolLimitExceeded("telemetry body \(body.count) exceeds \(transport.limits.maxBatchBytes)")
        }
        guard let url = URL(string: rawURL) else { throw ColabTrainerError.invalidConfiguration("invalid telemetry URL") }
        var request = URLRequest(url: url, timeoutInterval: max(0.2, min(timeoutSeconds, transport.limits.timeoutSeconds)))
        request.httpMethod = "POST"
        request.httpBody = body
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        let timestamp = String(Int64(now))
        request.setValue(timestamp, forHTTPHeaderField: "X-Basalt-Timestamp")
        if let secretData {
            var signedPayload = Data(timestamp.utf8); signedPayload.append(0x2E); signedPayload.append(body)
            request.setValue(PureCrypto.hmacSHA256Hex(key: secretData, message: signedPayload), forHTTPHeaderField: "X-Basalt-Signature")
        }
        do {
            let (respData, statusCode) = try await BoundedNoRedirectHTTPClient.perform(request: request, maxResponseBytes: transport.limits.maxResponseBytes)
            guard (200 ..< 300).contains(statusCode) else {
                breaker.recordFailure(nowSeconds: Date().timeIntervalSince1970)
                throw ColabTrainerError.transportFailed("non-2xx telemetry push status \(statusCode)")
            }
            let ack = try JSONDecoder().decode(TelemetryAckPayload.self, from: respData)
            guard ack.matches(envelope.identity) else {
                breaker.recordFailure(nowSeconds: Date().timeIntervalSince1970)
                throw ColabTrainerError.transportFailed("telemetry ack identity mismatch")
            }
            breaker.recordSuccess()
            return .delivered(envelope.identity)
        } catch let err as ColabTrainerError {
            throw err
        } catch {
            breaker.recordFailure(nowSeconds: Date().timeIntervalSince1970)
            throw ColabTrainerError.transportFailed("telemetry push error: \(error)")
        }
    }

    public func flush(timeoutSeconds: Double) async throws {}
}

public actor CompositeTelemetrySink: HostTelemetrySinkAdapter {
    public nonisolated let name = "composite"
    private let spool: DurableJSONLSpoolSink
    private let remote: HTTPPushTelemetrySink
    private let defaultTimeoutSeconds: Double
    private var isDraining = false

    public init(spool: DurableJSONLSpoolSink, remote: HTTPPushTelemetrySink, defaultTimeoutSeconds: Double = 5.0) {
        self.spool = spool
        self.remote = remote
        self.defaultTimeoutSeconds = max(0.2, defaultTimeoutSeconds)
    }

    public func emit(_ envelope: TelemetryEnvelope) async throws {
        try await spool.emit(envelope)
        await drainFIFO(timeoutSeconds: defaultTimeoutSeconds)
    }

    public func flush(timeoutSeconds: Double) async throws {
        await drainFIFO(timeoutSeconds: max(0.2, timeoutSeconds))
        try await spool.flush(timeoutSeconds: timeoutSeconds)
    }

    private func drainFIFO(timeoutSeconds: Double) async {
        guard !isDraining else { return }
        isDraining = true
        defer { isDraining = false }
        let clock = ContinuousClock()
        let deadline = clock.now + .milliseconds(Int64(max(0.2, timeoutSeconds) * 1_000.0))
        let pending = await spool.drainAll()
        for env in pending {
            let dur = clock.now.duration(to: deadline)
            let rem = Double(dur.components.seconds) + Double(dur.components.attoseconds) / 1e18
            if rem <= 0.05 { break }
            do {
                let outcome = try await remote.deliver(env, timeoutSeconds: rem)
                guard case .delivered(let ackID) = outcome else { break }
                try await spool.acknowledgeExact(ackID)
            } catch {
                break
            }
        }
    }
}

private struct TelemetryAckPayload: Decodable {
    let status: String
    let runID: String
    let generationID: String
    let epoch: UInt64
    let seq: UInt64

    func matches(_ id: TelemetryIdentity) -> Bool {
        (status == "accepted" || status == "duplicate") && runID == id.runID && generationID == id.generationID && epoch == id.epoch && seq == id.seq
    }
}

private final class BoundedNoRedirectHTTPClient: NSObject, URLSessionDataDelegate, Sendable {
    private struct State {
        var buffer = Data()
        var statusCode = 0
        var overflowed = false
        var continuation: CheckedContinuation<(Data, Int), any Error>?
    }

    private let maxResponseBytes: Int
    private let state = Mutex<State>(State())

    private init(maxResponseBytes: Int) {
        self.maxResponseBytes = maxResponseBytes
        super.init()
    }

    static func perform(request: URLRequest, maxResponseBytes: Int) async throws -> (Data, Int) {
        let delegate = BoundedNoRedirectHTTPClient(maxResponseBytes: maxResponseBytes)
        let config = URLSessionConfiguration.ephemeral
        config.httpShouldSetCookies = false
        config.urlCache = nil
        config.httpMaximumConnectionsPerHost = 1
        let clampedTimeout = min(max(request.timeoutInterval, 0.2), 30.0)
        config.timeoutIntervalForRequest = clampedTimeout
        config.timeoutIntervalForResource = clampedTimeout
        var boundedRequest = request
        boundedRequest.timeoutInterval = clampedTimeout
        boundedRequest.setValue("close", forHTTPHeaderField: "Connection")
        let session = URLSession(configuration: config, delegate: delegate, delegateQueue: nil)
        defer { session.finishTasksAndInvalidate() }
        return try await withCheckedThrowingContinuation { cont in
            delegate.state.withLock { $0.continuation = cont }
            session.dataTask(with: boundedRequest).resume()
        }
    }

    func urlSession(_ session: URLSession, task: URLSessionTask, willPerformHTTPRedirection response: HTTPURLResponse, newRequest request: URLRequest, completionHandler: @escaping (URLRequest?) -> Void) {
        completionHandler(nil)
    }

    func urlSession(_ session: URLSession, dataTask: URLSessionDataTask, didReceive response: URLResponse, completionHandler: @escaping (URLSession.ResponseDisposition) -> Void) {
        let code = (response as? HTTPURLResponse)?.statusCode ?? 0
        let tooLarge = response.expectedContentLength > Int64(maxResponseBytes)
        state.withLock {
            $0.statusCode = code
            if tooLarge { $0.overflowed = true }
        }
        completionHandler(tooLarge ? .cancel : .allow)
    }

    func urlSession(_ session: URLSession, dataTask: URLSessionDataTask, didReceive data: Data) {
        let exceeded = state.withLock { st -> Bool in
            if st.buffer.count + data.count > maxResponseBytes {
                st.overflowed = true
                return true
            }
            st.buffer.append(data)
            return false
        }
        if exceeded { dataTask.cancel() }
    }

    func urlSession(_ session: URLSession, task: URLSessionTask, didCompleteWithError error: (any Error)?) {
        let snapshot = state.withLock { st -> (CheckedContinuation<(Data, Int), any Error>?, Data, Int, Bool) in
            let cont = st.continuation
            st.continuation = nil
            return (cont, st.buffer, st.statusCode, st.overflowed)
        }
        guard let cont = snapshot.0 else { return }
        if snapshot.3 {
            cont.resume(throwing: ColabTrainerError.spoolLimitExceeded("telemetry response exceeded maxResponseBytes"))
        } else if let error {
            cont.resume(throwing: error)
        } else {
            cont.resume(returning: (snapshot.1, snapshot.2))
        }
    }
}

private func makeTelemetryEncoder() -> JSONEncoder {
    let encoder = JSONEncoder()
    encoder.nonConformingFloatEncodingStrategy = .convertToString(positiveInfinity: "Infinity", negativeInfinity: "-Infinity", nan: "NaN")
    return encoder
}

private func makeTelemetryDecoder() -> JSONDecoder {
    let decoder = JSONDecoder()
    decoder.nonConformingFloatDecodingStrategy = .convertFromString(positiveInfinity: "Infinity", negativeInfinity: "-Infinity", nan: "NaN")
    return decoder
}

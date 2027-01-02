import Darwin
import Foundation
import Synchronization

public enum UCIChessError: Error, Sendable, Equatable, CustomStringConvertible {
    case invalidExecutablePath(String)
    case executableOutsideAllowedRoots(String)
    case notRegularExecutable(String)
    case launchFailed(String)
    case processExited(Int32, stderr: String)
    case protocolViolation(String)
    case timeout(operation: String, timeoutMs: Int)
    case cancelled
    case closed
    case illegalEngineMove(uci: String, fen: String)

    public var description: String {
        switch self {
        case .invalidExecutablePath(let path):
            "Invalid UCI executable path: \(path)"
        case .executableOutsideAllowedRoots(let path):
            "UCI executable path '\(path)' is outside allowed roots"
        case .notRegularExecutable(let path):
            "UCI path '\(path)' is not an executable regular file"
        case .launchFailed(let reason):
            "Failed to launch UCI engine: \(reason)"
        case .processExited(let code, _):
            "UCI engine exited with status \(code)"
        case .protocolViolation(let detail):
            "UCI protocol violation: \(detail)"
        case .timeout(let operation, let timeoutMs):
            "UCI operation '\(operation)' timed out after \(timeoutMs)ms"
        case .cancelled:
            "UCI engine operation cancelled"
        case .closed:
            "UCI engine transport is closed"
        case .illegalEngineMove(let uci, let fen):
            "UCI engine emitted illegal move '\(uci)' for FEN '\(fen)'"
        }
    }
}

public struct UCIChessSandboxPolicy: Sendable, Equatable {
    public static let defaultAllowedRoots: [String] = [
        "/opt/homebrew",
        "/usr/local",
        "/usr/bin",
        "/bin",
        "~/.basalt/engines",
    ]

    private static let allowedExtraEnvKeys: Set<String> = [
        "HOME", "USER", "TMPDIR", "LANG", "LC_ALL",
    ]

    public let allowedRoots: [String]
    public let maxLineBytes: Int
    public let maxStderrBytes: Int
    public let maxBufferedLines: Int
    public let shutdownGracePeriod: Duration

    public init(
        allowedRoots: [String] = UCIChessSandboxPolicy.defaultAllowedRoots,
        maxLineBytes: Int = 65_536,
        maxStderrBytes: Int = 65_536,
        maxBufferedLines: Int = 4_096,
        shutdownGracePeriod: Duration = .milliseconds(150)
    ) {
        self.allowedRoots = allowedRoots
        self.maxLineBytes = max(1024, maxLineBytes)
        self.maxStderrBytes = max(1024, maxStderrBytes)
        self.maxBufferedLines = max(64, maxBufferedLines)
        self.shutdownGracePeriod = shutdownGracePeriod
    }

    public static func scrubbedEnvironment(
        homeDirectory: String = FileManager.default.homeDirectoryForCurrentUser.path,
        temporaryDirectory: String = FileManager.default.temporaryDirectory.path,
        extraSafe: [String: String] = [:]
    ) -> [String: String] {
        var clean: [String: String] = [
            "PATH": "/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin",
            "HOME": homeDirectory,
            "TMPDIR": temporaryDirectory,
            "LANG": "C.UTF-8",
        ]
        for (key, value) in extraSafe where allowedExtraEnvKeys.contains(key) && !value.isEmpty {
            clean[key] = value
        }
        return clean
    }

    public func validateExecutable(at rawPath: String) throws(UCIChessError) -> String {
        let trimmed = rawPath.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty, !trimmed.contains("\0") else {
            throw .invalidExecutablePath(rawPath)
        }
        let expanded = (trimmed as NSString).expandingTildeInPath
        guard !expanded.split(separator: "/").contains("..") else {
            throw .invalidExecutablePath(rawPath)
        }
        let resolvedPath = URL(fileURLWithPath: expanded).standardizedFileURL.resolvingSymlinksInPath().path
        guard Self.isPath(resolvedPath, containedInAnyOf: allowedRoots) else {
            throw .executableOutsideAllowedRoots(resolvedPath)
        }
        let fd = Darwin.open(resolvedPath, O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC)
        guard fd >= 0 else {
            throw .notRegularExecutable(resolvedPath)
        }
        defer { _ = Darwin.close(fd) }
        var statBuf = stat()
        guard Darwin.fstat(fd, &statBuf) == 0,
              (statBuf.st_mode & S_IFMT) == S_IFREG,
              (statBuf.st_mode & 0o111) != 0,
              Darwin.access(resolvedPath, X_OK) == 0
        else {
            throw .notRegularExecutable(resolvedPath)
        }
        return resolvedPath
    }

    public static func isPath(_ candidatePath: String, containedInAnyOf roots: [String]) -> Bool {
        let resolvedCandidate = URL(fileURLWithPath: candidatePath).standardizedFileURL.resolvingSymlinksInPath().path
        for rawRoot in roots {
            let expandedRoot = (rawRoot as NSString).expandingTildeInPath
            let resolvedRoot = URL(fileURLWithPath: expandedRoot).standardizedFileURL.resolvingSymlinksInPath().path
            if resolvedCandidate == resolvedRoot { return true }
            let prefix = resolvedRoot == "/" ? "/" : resolvedRoot + "/"
            if resolvedCandidate.hasPrefix(prefix) { return true }
        }
        return false
    }
}

public protocol UCIChessLineTransport: Sendable {
    func start() async throws
    func sendLine(_ line: String) async throws
    func nextLine(timeout: Duration) async throws -> String?
    func close() async
    var stderrSnapshot: String { get async }
}

public actor UCIChessScriptedTransport: UCIChessLineTransport {
    private var responseQueue: [String]
    private var closed = false
    private let lineDelay: Duration
    private let sleepFor: @Sendable (Duration) async throws -> Void
    private let responder: (@Sendable (String) -> [String])?
    public private(set) var sentCommands: [String] = []
    public private(set) var closeCount: Int = 0

    public init(
        responses: [String] = [],
        lineDelay: Duration = .zero,
        clock: any Clock<Duration> = ContinuousClock(),
        responder: (@Sendable (String) -> [String])? = nil
    ) {
        self.responseQueue = responses
        self.lineDelay = lineDelay
        self.sleepFor = UCIChessProcessTransport.makeSleeper(clock)
        self.responder = responder
    }

    public var stderrSnapshot: String { "" }

    public func start() async throws {
        if closed { throw UCIChessError.closed }
    }

    public func sendLine(_ line: String) async throws {
        guard !closed else { throw UCIChessError.closed }
        sentCommands.append(line)
        if let responder {
            responseQueue.append(contentsOf: responder(line))
        }
    }

    public func nextLine(timeout: Duration) async throws -> String? {
        guard !closed else { throw UCIChessError.closed }
        if lineDelay > .zero {
            try await sleepFor(min(lineDelay, timeout))
            if lineDelay > timeout {
                throw UCIChessError.timeout(operation: "readLine", timeoutMs: UCIChessProcessTransport.milliseconds(timeout))
            }
        }
        guard !responseQueue.isEmpty else { return nil }
        return responseQueue.removeFirst()
    }

    public func close() async {
        closed = true
        closeCount += 1
    }
}

private final class UCIChessPipeBox: Sendable {
    struct State {
        var stdoutBuffer = Data()
        var pendingLines: [String] = []
        var stderrBytes = Data()
        var stdoutEOF = false
        var terminationStatus: Int32?
        var nextWaiterId: UInt64 = 1
        var lineWaiters: [(id: UInt64, cont: CheckedContinuation<String?, any Error>)] = []
        var cancelledLineWaiters: Set<UInt64> = []
        var exitWaiter: (id: UInt64, cont: CheckedContinuation<Int32, Never>)?
        var cancelledExitWaiters: Set<UInt64> = []
    }

    private enum LinePopOutcome {
        case value(String?)
        case wait
        case cancelled
    }

    private let state = Mutex(State())
    private let maxLineBytes: Int
    private let maxStderrBytes: Int
    private let maxBufferedLines: Int

    init(maxLineBytes: Int, maxStderrBytes: Int, maxBufferedLines: Int) {
        self.maxLineBytes = maxLineBytes
        self.maxStderrBytes = maxStderrBytes
        self.maxBufferedLines = maxBufferedLines
    }

    func appendStdout(_ chunk: Data) {
        var resumed: [(CheckedContinuation<String?, any Error>, String)] = []
        state.withLock { s in
            s.stdoutBuffer.append(chunk)
            if s.stdoutBuffer.count > maxLineBytes * 4 {
                s.stdoutBuffer.removeFirst(s.stdoutBuffer.count - maxLineBytes * 2)
            }
            Self.extractLines(from: &s.stdoutBuffer, into: &s.pendingLines, maxLineBytes: maxLineBytes, maxBufferedLines: maxBufferedLines)
            while !s.pendingLines.isEmpty, !s.lineWaiters.isEmpty {
                let waiter = s.lineWaiters.removeFirst()
                resumed.append((waiter.cont, s.pendingLines.removeFirst()))
            }
        }
        for (cont, line) in resumed { cont.resume(returning: line) }
    }

    func markStdoutEOF() {
        var resumed: [(CheckedContinuation<String?, any Error>, String?)] = []
        state.withLock { s in
            if !s.stdoutBuffer.isEmpty {
                let trailing = String(decoding: s.stdoutBuffer, as: UTF8.self)
                    .trimmingCharacters(in: CharacterSet(charactersIn: "\r\n"))
                s.stdoutBuffer.removeAll(keepingCapacity: false)
                if !trailing.isEmpty, s.pendingLines.count < maxBufferedLines {
                    s.pendingLines.append(trailing)
                }
            }
            s.stdoutEOF = true
            while !s.lineWaiters.isEmpty {
                let waiter = s.lineWaiters.removeFirst()
                let value: String? = s.pendingLines.isEmpty ? nil : s.pendingLines.removeFirst()
                resumed.append((waiter.cont, value))
            }
        }
        for (cont, value) in resumed { cont.resume(returning: value) }
    }

    func appendStderr(_ chunk: Data) {
        state.withLock { s in
            guard s.stderrBytes.count < maxStderrBytes else { return }
            s.stderrBytes.append(contentsOf: chunk.prefix(maxStderrBytes - s.stderrBytes.count))
        }
    }

    func stderrText() -> String {
        state.withLock { String(decoding: $0.stderrBytes, as: UTF8.self) }
    }

    func finishProcess(status: Int32) {
        var exitCont: CheckedContinuation<Int32, Never>?
        state.withLock { s in
            s.terminationStatus = status
            exitCont = s.exitWaiter?.cont
            s.exitWaiter = nil
        }
        exitCont?.resume(returning: status)
    }

    var terminationStatus: Int32? {
        state.withLock { $0.terminationStatus }
    }

    func reserveWaiterId() -> UInt64 {
        state.withLock { s in
            let id = s.nextWaiterId
            s.nextWaiterId &+= 1
            return id
        }
    }

    func awaitNextLine(waiterId: UInt64) async throws -> String? {
        try await withTaskCancellationHandler {
            try await withCheckedThrowingContinuation { cont in
                let outcome: LinePopOutcome = state.withLock { s in
                    if s.cancelledLineWaiters.remove(waiterId) != nil { return .cancelled }
                    if !s.pendingLines.isEmpty { return .value(s.pendingLines.removeFirst()) }
                    if s.stdoutEOF { return .value(nil) }
                    s.lineWaiters.append((waiterId, cont))
                    return .wait
                }
                switch outcome {
                case .value(let line): cont.resume(returning: line)
                case .cancelled: cont.resume(throwing: CancellationError())
                case .wait: break
                }
            }
        } onCancel: {
            cancelLineWaiter(id: waiterId)
        }
    }

    func cancelLineWaiter(id: UInt64) {
        let toCancel: CheckedContinuation<String?, any Error>? = state.withLock { s in
            if let idx = s.lineWaiters.firstIndex(where: { $0.id == id }) {
                return s.lineWaiters.remove(at: idx).cont
            }
            s.cancelledLineWaiters.insert(id)
            return nil
        }
        toCancel?.resume(throwing: CancellationError())
    }

    func awaitExit(waiterId: UInt64) async -> Int32 {
        await withTaskCancellationHandler {
            await withCheckedContinuation { cont in
                let immediate: Int32? = state.withLock { s in
                    if let status = s.terminationStatus { return status }
                    if s.cancelledExitWaiters.remove(waiterId) != nil { return -1 }
                    s.exitWaiter = (waiterId, cont)
                    return nil
                }
                if let immediate { cont.resume(returning: immediate) }
            }
        } onCancel: {
            cancelExitWaiter(id: waiterId)
        }
    }

    private func cancelExitWaiter(id: UInt64) {
        let toCancel: CheckedContinuation<Int32, Never>? = state.withLock { s in
            if let waiter = s.exitWaiter, waiter.id == id {
                s.exitWaiter = nil
                return waiter.cont
            }
            s.cancelledExitWaiters.insert(id)
            return nil
        }
        toCancel?.resume(returning: -1)
    }

    private static func extractLines(
        from buffer: inout Data,
        into queue: inout [String],
        maxLineBytes: Int,
        maxBufferedLines: Int
    ) {
        while let newlineIndex = buffer.firstIndex(of: 0x0A) {
            let lineSlice = buffer[buffer.startIndex ..< newlineIndex]
            buffer.removeSubrange(buffer.startIndex ..< buffer.index(after: newlineIndex))
            let clipped = lineSlice.count > maxLineBytes ? lineSlice.prefix(maxLineBytes) : lineSlice
            var line = String(decoding: clipped, as: UTF8.self)
            if line.hasSuffix("\r") { line.removeLast() }
            if queue.count >= maxBufferedLines { queue.removeFirst() }
            queue.append(line)
        }
    }
}

public actor UCIChessProcessTransport: UCIChessLineTransport {
    private let executablePath: String
    private let arguments: [String]
    private let policy: UCIChessSandboxPolicy
    private let sleepFor: @Sendable (Duration) async throws -> Void
    private var process: Process?
    private var stdinHandle: FileHandle?
    private var outReadHandle: FileHandle?
    private var errReadHandle: FileHandle?
    private var box: UCIChessPipeBox?
    private var processGroupOwned = false
    private var pid: Int32 = 0
    private var closed = false

    public init(
        executablePath: String,
        arguments: [String] = [],
        policy: UCIChessSandboxPolicy = UCIChessSandboxPolicy(),
        clock: any Clock<Duration> = ContinuousClock()
    ) {
        self.executablePath = executablePath
        self.arguments = arguments
        self.policy = policy
        self.sleepFor = Self.makeSleeper(clock)
    }

    public var processIdentifier: Int32 { pid }
    public var hasOwnProcessGroup: Bool { processGroupOwned }
    public var stderrSnapshot: String { box?.stderrText() ?? "" }

    public func start() async throws {
        guard !closed else { throw UCIChessError.closed }
        guard process == nil else { return }
        let verifiedPath = try policy.validateExecutable(at: executablePath)
        let pipeBox = UCIChessPipeBox(
            maxLineBytes: policy.maxLineBytes,
            maxStderrBytes: policy.maxStderrBytes,
            maxBufferedLines: policy.maxBufferedLines
        )
        let proc = Process()
        proc.executableURL = URL(fileURLWithPath: verifiedPath)
        proc.arguments = arguments
        proc.environment = UCIChessSandboxPolicy.scrubbedEnvironment()
        let (inPipe, outPipe, errPipe) = (Pipe(), Pipe(), Pipe())
        proc.standardInput = inPipe
        proc.standardOutput = outPipe
        proc.standardError = errPipe
        Self.installHandlers(outPipe: outPipe, errPipe: errPipe, box: pipeBox)
        proc.terminationHandler = { finished in pipeBox.finishProcess(status: finished.terminationStatus) }
        do {
            try proc.run()
        } catch {
            Self.clearHandlersAndClose(inPipe: inPipe, outPipe: outPipe, errPipe: errPipe)
            throw UCIChessError.launchFailed(error.localizedDescription)
        }
        try? outPipe.fileHandleForWriting.close()
        try? errPipe.fileHandleForWriting.close()
        try? inPipe.fileHandleForReading.close()
        let writeHandle = inPipe.fileHandleForWriting
        if writeHandle.fileDescriptor >= 0 { _ = Darwin.fcntl(writeHandle.fileDescriptor, F_SETNOSIGPIPE, 1) }
        pid = proc.processIdentifier
        processGroupOwned = Self.assignProcessGroup(pid: pid)
        process = proc
        stdinHandle = writeHandle
        outReadHandle = outPipe.fileHandleForReading
        errReadHandle = errPipe.fileHandleForReading
        box = pipeBox
    }

    public func sendLine(_ line: String) async throws {
        guard !closed else { throw UCIChessError.closed }
        if process == nil { try await start() }
        guard let stdinHandle, let box, box.terminationStatus == nil else {
            throw UCIChessError.processExited(box?.terminationStatus ?? -1, stderr: box?.stderrText() ?? "")
        }
        do {
            try stdinHandle.write(contentsOf: Data((line + "\n").utf8))
        } catch {
            throw UCIChessError.processExited(box.terminationStatus ?? -1, stderr: box.stderrText())
        }
    }

    public func nextLine(timeout: Duration) async throws -> String? {
        guard !closed else { throw UCIChessError.closed }
        if process == nil { try await start() }
        guard let box else { throw UCIChessError.closed }
        let waiterId = box.reserveWaiterId()
        let sleeper = sleepFor
        return try await withThrowingTaskGroup(of: String?.self) { group in
            group.addTask { try await box.awaitNextLine(waiterId: waiterId) }
            group.addTask {
                try await sleeper(timeout)
                throw UCIChessError.timeout(operation: "readLine", timeoutMs: Self.milliseconds(timeout))
            }
            guard let first = try await group.next() else { return nil }
            group.cancelAll()
            return first
        }
    }

    public func close() async {
        await withTaskCancellationShield {
            guard !closed else { return }
            closed = true
            if let stdinHandle, let box, box.terminationStatus == nil {
                try? stdinHandle.write(contentsOf: Data("quit\n".utf8))
            }
            try? stdinHandle?.close()
            stdinHandle = nil
            await terminateAndReap()
            outReadHandle?.readabilityHandler = nil
            errReadHandle?.readabilityHandler = nil
            try? outReadHandle?.close()
            try? errReadHandle?.close()
            box?.markStdoutEOF()
            outReadHandle = nil
            errReadHandle = nil
            process = nil
        }
    }

    private func terminateAndReap() async {
        guard let box, pid > 0, box.terminationStatus == nil else { return }
        Self.signalGroup(pid: pid, ownGroup: processGroupOwned, signal: SIGTERM)
        await waitForExit(box)
        guard box.terminationStatus == nil else { return }
        Self.signalGroup(pid: pid, ownGroup: processGroupOwned, signal: SIGKILL)
        await waitForExit(box)
    }

    private func waitForExit(_ box: UCIChessPipeBox) async {
        let waiterId = box.reserveWaiterId()
        let sleeper = sleepFor
        let grace = policy.shutdownGracePeriod
        await withTaskGroup(of: Void.self) { group in
            group.addTask {
                _ = await box.awaitExit(waiterId: waiterId)
            }
            group.addTask {
                try? await sleeper(grace)
            }
            _ = await group.next()
            group.cancelAll()
        }
    }
}

private extension UCIChessProcessTransport {
    static func makeSleeper(_ clock: any Clock<Duration>) -> @Sendable (Duration) async throws -> Void {
        openSleeper(clock)
    }

    static func openSleeper<C: Clock>(_ clock: C) -> @Sendable (Duration) async throws -> Void where C.Duration == Duration {
        { duration in
            guard duration > .zero else { return }
            try await clock.sleep(until: clock.now.advanced(by: duration), tolerance: nil)
        }
    }
    static func installHandlers(outPipe: Pipe, errPipe: Pipe, box: UCIChessPipeBox) {
        outPipe.fileHandleForReading.readabilityHandler = { handle in
            let chunk = handle.availableData
            if chunk.isEmpty {
                handle.readabilityHandler = nil
                box.markStdoutEOF()
            } else {
                box.appendStdout(chunk)
            }
        }
        errPipe.fileHandleForReading.readabilityHandler = { handle in
            let chunk = handle.availableData
            if chunk.isEmpty {
                handle.readabilityHandler = nil
            } else {
                box.appendStderr(chunk)
            }
        }
    }

    static func clearHandlersAndClose(inPipe: Pipe, outPipe: Pipe, errPipe: Pipe) {
        outPipe.fileHandleForReading.readabilityHandler = nil
        errPipe.fileHandleForReading.readabilityHandler = nil
        try? inPipe.fileHandleForReading.close()
        try? inPipe.fileHandleForWriting.close()
        try? outPipe.fileHandleForReading.close()
        try? outPipe.fileHandleForWriting.close()
        try? errPipe.fileHandleForReading.close()
        try? errPipe.fileHandleForWriting.close()
    }

    static func assignProcessGroup(pid: Int32) -> Bool {
        guard pid > 0 else { return false }
        if Darwin.setpgid(pid, pid) == 0 { return true }
        return errno == EACCES ? (Darwin.getpgid(pid) == pid) : false
    }

    static func signalGroup(pid: Int32, ownGroup: Bool, signal: Int32) {
        guard pid > 0 else { return }
        _ = Darwin.kill(ownGroup ? -pid : pid, signal)
    }

    static func milliseconds(_ duration: Duration) -> Int {
        let (secMs, mulOverflow) = duration.components.seconds.multipliedReportingOverflow(by: 1000)
        let fracMs = duration.components.attoseconds / 1_000_000_000_000_000
        if mulOverflow { return duration.components.seconds >= 0 ? Int.max : Int.min }
        let (total, addOverflow) = secMs.addingReportingOverflow(fracMs)
        if addOverflow { return secMs >= 0 ? Int.max : Int.min }
        return Int(clamping: total)
    }
}

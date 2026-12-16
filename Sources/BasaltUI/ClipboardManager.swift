import Foundation
import Synchronization
#if canImport(Glibc)
import Glibc
#endif

public enum ClipboardError: Error, LocalizedError {
    case toolNotAvailable
    case operationFailed(String)
    case notSupported

    public var errorDescription: String? {
        switch self {
        case .toolNotAvailable:
            return "Clipboard tool not available. Install pbcopy (macOS) or xclip/xsel (Linux)."
        case .operationFailed(let message):
            return "Clipboard operation failed: \(message)"
        case .notSupported:
            return "Clipboard not supported on this platform"
        }
    }
}

public enum ClipboardTool: String, Sendable {
    case pbcopy
    case pbpaste
    case xclip
    case xsel
    case none

    var copyCommand: [String]? {
        switch self {
        case .pbcopy:
            return ["/usr/bin/pbcopy"]
        case .xclip:
            return ["/usr/bin/xclip", "-selection", "clipboard"]
        case .xsel:
            return ["/usr/bin/xsel", "--clipboard", "--input"]
        case .pbpaste, .none:
            return nil
        }
    }

    var pasteCommand: [String]? {
        switch self {
        case .pbpaste:
            return ["/usr/bin/pbpaste"]
        case .xclip:
            return ["/usr/bin/xclip", "-selection", "clipboard", "-o"]
        case .xsel:
            return ["/usr/bin/xsel", "--clipboard", "--output"]
        case .pbcopy, .none:
            return nil
        }
    }
}

private struct ClipboardPipeResult: Sendable {
    var stdout: Data
    var stderr: Data
    var terminationStatus: Int32
}

private struct ClipboardRelayState: Sendable {
    let inputBytes: [UInt8]
    var offset = 0
    var stdoutData = Data()
    var stderrData = Data()
    var stdoutDone = false
    var stderrDone = false
    var exited = false
    var terminationStatus: Int32 = 0
    var finished = false
    var stdinClosed = false
    var continuation: CheckedContinuation<ClipboardPipeResult, any Error>?
}

private final class ClipboardRelayBox: Sendable {
    private let state: Mutex<ClipboardRelayState>

    init(inputBytes: [UInt8], hasStdin: Bool) {
        self.state = Mutex(ClipboardRelayState(inputBytes: inputBytes, stdinClosed: !hasStdin))
    }

    var hasInput: Bool { state.withLock { !$0.inputBytes.isEmpty } }

    func installContinuation(_ continuation: CheckedContinuation<ClipboardPipeResult, any Error>) {
        enum InstallOutcome {
            case pending
            case cancelNow
            case ready(ClipboardPipeResult)
        }
        let outcome = state.withLock { current -> InstallOutcome in
            if current.finished || Task.isCancelled {
                current.finished = true
                return .cancelNow
            }
            if current.exited && current.stdoutDone && current.stderrDone {
                current.finished = true
                return .ready(Self.snapshot(current))
            }
            current.continuation = continuation
            return .pending
        }
        switch outcome {
        case .pending: break
        case .cancelNow: continuation.resume(throwing: CancellationError())
        case .ready(let result): continuation.resume(returning: result)
        }
    }

    func drainWrite(fd: Int32) -> Bool {
        state.withLock { current -> Bool in
            guard !current.stdinClosed else { return false }
            if current.finished {
                current.stdinClosed = true
                return true
            }
            while current.offset < current.inputBytes.count {
                let wrote = current.inputBytes[current.offset...].withUnsafeBytes { raw -> Int in
                    guard let base = raw.baseAddress, raw.count > 0 else { return 0 }
                    return write(fd, base, raw.count)
                }
                if wrote > 0 { current.offset += wrote; continue }
                if wrote < 0 && errno == EINTR { continue }
                if wrote < 0 && (errno == EAGAIN || errno == EWOULDBLOCK) { return false }
                current.stdinClosed = true
                return true
            }
            current.stdinClosed = true
            return true
        }
    }

    func markStdinClosed() -> Bool {
        state.withLock { current in
            guard !current.stdinClosed else { return false }
            current.stdinClosed = true
            return true
        }
    }

    func append(_ chunk: Data, isError: Bool) {
        state.withLock { current in
            if isError { current.stderrData.append(chunk) } else { current.stdoutData.append(chunk) }
        }
    }

    func markReadEOF(isError: Bool) {
        let ready = state.withLock { current -> (CheckedContinuation<ClipboardPipeResult, any Error>, ClipboardPipeResult)? in
            if isError { current.stderrDone = true } else { current.stdoutDone = true }
            return Self.takeResultIfReady(&current)
        }
        ready?.0.resume(returning: ready!.1)
    }

    func markExited(status: Int32) {
        let ready = state.withLock { current -> (CheckedContinuation<ClipboardPipeResult, any Error>, ClipboardPipeResult)? in
            current.exited = true
            current.terminationStatus = status
            return Self.takeResultIfReady(&current)
        }
        ready?.0.resume(returning: ready!.1)
    }

    func fail(_ error: any Error) {
        let cont = state.withLock { current -> CheckedContinuation<ClipboardPipeResult, any Error>? in
            guard !current.finished else { return nil }
            current.finished = true
            let pending = current.continuation
            current.continuation = nil
            return pending
        }
        cont?.resume(throwing: error)
    }

    func cancel() {
        let cont = state.withLock { current -> CheckedContinuation<ClipboardPipeResult, any Error>? in
            guard !current.finished else { return nil }
            current.finished = true
            let pending = current.continuation
            current.continuation = nil
            return pending
        }
        cont?.resume(throwing: CancellationError())
    }

    private static func snapshot(_ current: ClipboardRelayState) -> ClipboardPipeResult {
        ClipboardPipeResult(
            stdout: current.stdoutData,
            stderr: current.stderrData,
            terminationStatus: current.terminationStatus
        )
    }

    private static func takeResultIfReady(
        _ current: inout ClipboardRelayState
    ) -> (CheckedContinuation<ClipboardPipeResult, any Error>, ClipboardPipeResult)? {
        guard !current.finished, current.exited, current.stdoutDone, current.stderrDone else { return nil }
        guard let continuation = current.continuation else { return nil }
        current.finished = true
        current.continuation = nil
        return (continuation, snapshot(current))
    }
}

private enum ClipboardPipeConfig {
    static func configure(_ handle: FileHandle, isWrite: Bool) {
        let fd = handle.fileDescriptor
        let flags = fcntl(fd, F_GETFL)
        if flags >= 0 {
            _ = fcntl(fd, F_SETFL, flags | O_NONBLOCK)
        }
        #if canImport(Darwin)
        if isWrite {
            _ = fcntl(fd, F_SETNOSIGPIPE, 1)
        }
        #endif
    }

    static func installIOHandlers(
        box: ClipboardRelayBox,
        stdin: FileHandle?,
        stdout: FileHandle,
        stderr: FileHandle
    ) {
        if let stdin {
            if box.hasInput {
                configure(stdin, isWrite: true)
                let stdinFD = stdin.fileDescriptor
                stdin.writeabilityHandler = { handle in
                    if box.drainWrite(fd: stdinFD) {
                        handle.writeabilityHandler = nil
                        try? handle.close()
                    }
                }
            } else {
                try? stdin.close()
            }
        }
        installReadHandler(stdout, box: box, isError: false)
        installReadHandler(stderr, box: box, isError: true)
    }

    private static func installReadHandler(_ handle: FileHandle, box: ClipboardRelayBox, isError: Bool) {
        handle.readabilityHandler = { readable in
            let chunk = readable.availableData
            if chunk.isEmpty {
                readable.readabilityHandler = nil
                box.markReadEOF(isError: isError)
            } else {
                box.append(chunk, isError: isError)
            }
        }
    }
}

public actor ClipboardManager {

    private var detectedTool: ClipboardTool?

    public init() {}

    public func copy(_ text: String) async throws {
        if Self.isRunningInCI() {
            throw ClipboardError.notSupported
        }
        let tool = await detectClipboardTool()
        guard tool != .none, let command = tool.copyCommand else {
            throw ClipboardError.toolNotAvailable
        }
        _ = try await runClipboardCommand(command, input: text)
    }

    public func paste() async throws -> String {
        if Self.isRunningInCI() {
            throw ClipboardError.notSupported
        }
        let tool = await detectPasteTool()
        guard tool != .none, let command = tool.pasteCommand else {
            throw ClipboardError.toolNotAvailable
        }
        return try await runClipboardCommand(command)
    }

    public func isAvailable() async -> Bool {
        if Self.isRunningInCI() {
            return false
        }
        let tool = await detectClipboardTool()
        return tool != .none
    }

    public func detectClipboardTool() async -> ClipboardTool {
        if let cached = detectedTool {
            return cached
        }
        let tool: ClipboardTool
        #if os(macOS)
        tool = FileManager.default.fileExists(atPath: "/usr/bin/pbcopy") ? .pbcopy : .none
        #elseif os(Linux)
        if FileManager.default.fileExists(atPath: "/usr/bin/xclip") {
            tool = .xclip
        } else if FileManager.default.fileExists(atPath: "/usr/bin/xsel") {
            tool = .xsel
        } else {
            tool = .none
        }
        #else
        tool = .none
        #endif
        detectedTool = tool
        return tool
    }

    private func detectPasteTool() async -> ClipboardTool {
        let copyTool = await detectClipboardTool()
        switch copyTool {
        case .pbcopy:
            return .pbpaste
        case .xclip:
            return .xclip
        case .xsel:
            return .xsel
        case .pbpaste, .none:
            return .none
        }
    }

    func runClipboardCommand(_ command: [String], input: String? = nil) async throws -> String {
        guard !command.isEmpty else {
            throw ClipboardError.operationFailed("Empty command")
        }
        let process = Process()
        process.executableURL = URL(fileURLWithPath: command[0])
        if command.count > 1 { process.arguments = Array(command.dropFirst()) }
        process.environment = [:]
        let inputPipe = input.map { _ in Pipe() }
        let outputPipe = Pipe()
        let errorPipe = Pipe()
        if let inputPipe { process.standardInput = inputPipe }
        process.standardOutput = outputPipe
        process.standardError = errorPipe
        let stdinHandle = inputPipe?.fileHandleForWriting
        let stdoutHandle = outputPipe.fileHandleForReading
        let stderrHandle = errorPipe.fileHandleForReading
        let box = ClipboardRelayBox(inputBytes: Array((input ?? "").utf8), hasStdin: stdinHandle != nil)
        ClipboardPipeConfig.installIOHandlers(box: box, stdin: stdinHandle, stdout: stdoutHandle, stderr: stderrHandle)
        process.terminationHandler = { finished in box.markExited(status: finished.terminationStatus) }
        defer {
            stdoutHandle.readabilityHandler = nil
            stderrHandle.readabilityHandler = nil
            if let stdinHandle, box.markStdinClosed() {
                stdinHandle.writeabilityHandler = nil
                try? stdinHandle.close()
            }
        }
        do {
            try process.run()
            let pid = process.processIdentifier
            let result = try await withTaskCancellationHandler {
                try await withCheckedThrowingContinuation { continuation in
                    box.installContinuation(continuation)
                }
            } onCancel: {
                if pid > 0 { kill(pid, SIGTERM) }
                box.cancel()
            }
            guard result.terminationStatus == 0 else {
                throw ClipboardError.operationFailed(String(data: result.stderr, encoding: .utf8) ?? "Unknown error")
            }
            return String(data: result.stdout, encoding: .utf8) ?? ""
        } catch is CancellationError {
            throw CancellationError()
        } catch let error as ClipboardError {
            throw error
        } catch {
            box.fail(error)
            throw ClipboardError.operationFailed(error.localizedDescription)
        }
    }

    public static func toolPath(for tool: ClipboardTool) -> String? {
        switch tool {
        case .pbcopy:
            return "/usr/bin/pbcopy"
        case .pbpaste:
            return "/usr/bin/pbpaste"
        case .xclip:
            return "/usr/bin/xclip"
        case .xsel:
            return "/usr/bin/xsel"
        case .none:
            return nil
        }
    }

    public static func isRunningInCI() -> Bool {
        let ciKeys = ["CI", "CONTINUOUS_INTEGRATION", "GITHUB_ACTIONS", "GITLAB_CI", "CIRCLECI"]
        let env = ProcessInfo.processInfo.environment
        return ciKeys.contains { env[$0] != nil }
    }

    public static func installationInstructions() -> String {
        #if os(macOS)
        return "Clipboard is built-in on macOS (pbcopy/pbpaste)"
        #elseif os(Linux)
        return """
        Install clipboard tools:

        Ubuntu/Debian:
          sudo apt-get install xclip
          # or
          sudo apt-get install xsel

        Fedora:
          sudo dnf install xclip
          # or
          sudo dnf install xsel

        Arch:
          sudo pacman -S xclip
          # or
          sudo pacman -S xsel
        """
        #else
        return "Clipboard not supported on this platform"
        #endif
    }
}

extension String {
    public func copyToClipboard() async throws {
        let manager = ClipboardManager()
        try await manager.copy(self)
    }
}

extension ClipboardManager {
    public func copyWithFeedback(_ text: String) async -> Bool {
        do {
            try await copy(text)
            print("✅ Copied to clipboard")
            return true
        } catch ClipboardError.toolNotAvailable {
            print("⚠️  Clipboard not available")
            print(Self.installationInstructions())
            return false
        } catch ClipboardError.notSupported {
            return false
        } catch {
            print("❌ Failed to copy: \(error.localizedDescription)")
            return false
        }
    }

    public func pasteWithFeedback() async -> String? {
        do {
            let text = try await paste()
            if !text.isEmpty {
                print("📋 Pasted \(text.count) characters from clipboard")
            }
            return text
        } catch ClipboardError.toolNotAvailable {
            print("⚠️  Clipboard not available")
            print(Self.installationInstructions())
            return nil
        } catch ClipboardError.notSupported {
            return nil
        } catch {
            print("❌ Failed to paste: \(error.localizedDescription)")
            return nil
        }
    }
}

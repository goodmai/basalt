import Darwin
import Dispatch
import Foundation
import Synchronization

public enum ShellCommandSpec: Sendable, Equatable {
    case shell(String)
    case executable(path: String, arguments: [String])
}

public struct ShellLaunchRequest: Sendable, Equatable {
    public let command: ShellCommandSpec
    public let workingDirectory: URL?
    public let environmentOverrides: [String: String]
    public let detachAfter: Duration?
    public let maxOutputBytes: Int

    public init(
        command: ShellCommandSpec,
        workingDirectory: URL? = nil,
        environmentOverrides: [String: String] = [:],
        detachAfter: Duration? = nil,
        maxOutputBytes: Int = 64 * 1024
    ) {
        self.command = command
        self.workingDirectory = workingDirectory
        self.environmentOverrides = environmentOverrides
        self.detachAfter = detachAfter
        self.maxOutputBytes = max(0, maxOutputBytes)
    }
}

public struct CompletedShellResult: Sendable, Equatable {
    public let exitCode: Int32
    public let stdout: String
    public let stderr: String
    public let stdoutTruncated: Bool
    public let stderrTruncated: Bool
    public let stdoutPath: String
    public let stderrPath: String
}

public struct DetachedShellResult: Sendable, Equatable {
    public let id: UUID
    public let pid: Int32
    public let pgid: Int32
    public let stdoutPath: String
    public let stderrPath: String
    public let startedAt: Date
}

public enum ShellRunOutcome: Sendable, Equatable {
    case completed(CompletedShellResult)
    case detached(DetachedShellResult)
}

public struct DetachedShellSnapshot: Sendable, Equatable {
    public let id: UUID
    public let pid: Int32
    public let pgid: Int32
    public let stdoutPath: String
    public let stderrPath: String
    public let isRunning: Bool
    public let exitCode: Int32?
}

public struct DetachedShellOutput: Sendable, Equatable {
    public let stdout: String
    public let stderr: String
    public let stdoutTruncated: Bool
    public let stderrTruncated: Bool
    public let isRunning: Bool
    public let exitCode: Int32?
}

public enum DetachableShellError: Error, Sendable, Equatable, LocalizedError {
    case invalidRequest(String)
    case launchFailed(String)
    case unknownDetachedProcess(UUID)
    case ioFailure(SessionFileError)

    public var errorDescription: String? {
        switch self {
        case .invalidRequest(let detail): "Invalid shell request: \(detail)"
        case .launchFailed(let detail): "Shell launch failed: \(detail)"
        case .unknownDetachedProcess(let id): "Unknown detached process: \(id.uuidString)"
        case .ioFailure(let err): err.localizedDescription
        }
    }
}

fileprivate final class ProcessCompletionBox: Sendable {
    struct State {
        var continuation: CheckedContinuation<Int32?, Never>?
        var done = false
        var code: Int32 = -1
        var exitSource: (any DispatchSourceProcess)?
    }

    let state = Mutex(State())

    var snapshot: (done: Bool, code: Int32?) {
        state.withLock { ($0.done, $0.done ? $0.code : nil) }
    }

    func attachExitSource(_ source: any DispatchSourceProcess) {
        let shouldCancel = state.withLock { s -> Bool in
            if s.done { return true }
            s.exitSource = source
            return false
        }
        if shouldCancel { source.cancel() }
    }

    func finish(code: Int32) {
        let (pending, source) = state.withLock { s -> (CheckedContinuation<Int32?, Never>?, (any DispatchSourceProcess)?) in
            guard !s.done else { return (nil, nil) }
            s.done = true
            s.code = code
            let cont = s.continuation
            s.continuation = nil
            let src = s.exitSource
            s.exitSource = nil
            return (cont, src)
        }
        source?.cancel()
        pending?.resume(returning: code)
    }

    func reapAndFinish(pid: Int32, normalize: (Int32) -> Int32) {
        let outcome = state.withLock { s -> (CheckedContinuation<Int32?, Never>?, (any DispatchSourceProcess)?, Int32)? in
            guard !s.done else { return nil }
            var status: Int32 = 0
            let waited = Darwin.waitpid(pid, &status, WNOHANG)
            let code: Int32
            if waited == pid {
                code = normalize(status)
            } else if waited < 0 && errno == ECHILD {
                code = -1
            } else {
                return nil
            }
            s.done = true
            s.code = code
            let cont = s.continuation
            s.continuation = nil
            let src = s.exitSource
            s.exitSource = nil
            return (cont, src, code)
        }
        guard let (pending, source, code) = outcome else { return }
        source?.cancel()
        pending?.resume(returning: code)
    }

    func cancelWait() {
        let pending: CheckedContinuation<Int32?, Never>? = state.withLock { s in
            let cont = s.continuation
            s.continuation = nil
            return cont
        }
        pending?.resume(returning: nil)
    }

    func waitForCompletion() async -> Int32? {
        await withTaskCancellationHandler {
            await withCheckedContinuation { continuation in
                let finishedCode: (done: Bool, code: Int32?) = state.withLock { s in
                    if s.done { return (true, s.code) }
                    if Task.isCancelled { return (true, nil) }
                    s.continuation = continuation
                    return (false, nil)
                }
                if finishedCode.done { continuation.resume(returning: finishedCode.code) }
            }
        } onCancel: {
            cancelWait()
        }
    }
}

public actor DetachableShellRunner {
    private struct ManagedProcess {
        let id: UUID
        let pid: Int32
        let pgid: Int32
        let ownGroup: Bool
        let stdoutRelative: String
        let stderrRelative: String
        let defaultMaxBytes: Int
        let startedAt: Date
        let box: ProcessCompletionBox
    }

    fileprivate enum RaceWinner: Sendable {
        case exited(Int32?)
        case detachTimedOut
    }

    public let logRoot: URL
    private var detached: [UUID: ManagedProcess] = [:]

    private static let allowedEnvKeys = ["HOME", "USER", "TMPDIR", "LANG", "LC_ALL"]
    private static let defaultPATH = "/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin"

    public init(logRoot: URL) throws(DetachableShellError) {
        do {
            self.logRoot = try SessionSecureFileIO.ensureDirectory(at: logRoot)
        } catch {
            throw .ioFailure(error)
        }
    }

    public static func scrubbedEnvironment(
        base: [String: String]? = nil,
        overrides: [String: String] = [:]
    ) -> [String: String] {
        let source = base ?? BasaltEnvironment.live.filtered(keys: Set(allowedEnvKeys))
        var clean: [String: String] = ["PATH": defaultPATH]
        for key in allowedEnvKeys {
            if let value = source[key], !value.isEmpty { clean[key] = value }
        }
        for (key, value) in overrides where !key.isEmpty && !key.contains("=") {
            clean[key] = value
        }
        return clean
    }

    public func run(_ request: ShellLaunchRequest) async throws -> ShellRunOutcome {
        try Task.checkCancellation()
        let runID = UUID()
        let stdoutRel = "\(runID.uuidString)/stdout.log"
        let stderrRel = "\(runID.uuidString)/stderr.log"
        let launched = try spawnProcess(
            request: request,
            stdoutRelative: stdoutRel,
            stderrRelative: stderrRel
        )
        let winner = await awaitExitOrDetach(box: launched.box, detachAfter: request.detachAfter)
        if Task.isCancelled {
            await terminateProcessGroup(
                pid: launched.pid,
                pgid: launched.pgid,
                ownGroup: launched.ownGroup,
                box: launched.box,
                gracePeriod: .milliseconds(200)
            )
            throw CancellationError()
        }
        switch winner {
        case .exited(let code):
            let outRead = try readLogPrefix(relativePath: stdoutRel, maxBytes: request.maxOutputBytes)
            let errRead = try readLogPrefix(relativePath: stderrRel, maxBytes: request.maxOutputBytes)
            return .completed(CompletedShellResult(
                exitCode: code ?? -1,
                stdout: String(decoding: outRead.data, as: UTF8.self),
                stderr: String(decoding: errRead.data, as: UTF8.self),
                stdoutTruncated: outRead.truncated,
                stderrTruncated: errRead.truncated,
                stdoutPath: logRoot.appending(component: stdoutRel).path,
                stderrPath: logRoot.appending(component: stderrRel).path
            ))
        case .detachTimedOut:
            let startedAt = Date()
            let managed = ManagedProcess(
                id: runID,
                pid: launched.pid,
                pgid: launched.pgid,
                ownGroup: launched.ownGroup,
                stdoutRelative: stdoutRel,
                stderrRelative: stderrRel,
                defaultMaxBytes: request.maxOutputBytes,
                startedAt: startedAt,
                box: launched.box
            )
            detached[runID] = managed
            return .detached(DetachedShellResult(
                id: runID,
                pid: launched.pid,
                pgid: launched.pgid,
                stdoutPath: logRoot.appending(component: stdoutRel).path,
                stderrPath: logRoot.appending(component: stderrRel).path,
                startedAt: startedAt
            ))
        }
    }

    public func listDetached() -> [DetachedShellSnapshot] {
        detached.values
            .sorted { $0.startedAt < $1.startedAt }
            .map { entry in
                let status = entry.box.snapshot
                return DetachedShellSnapshot(
                    id: entry.id,
                    pid: entry.pid,
                    pgid: entry.pgid,
                    stdoutPath: logRoot.appending(component: entry.stdoutRelative).path,
                    stderrPath: logRoot.appending(component: entry.stderrRelative).path,
                    isRunning: !status.done,
                    exitCode: status.code
                )
            }
    }

    public func readDetachedOutput(
        id: UUID,
        maxBytes: Int? = nil
    ) throws(DetachableShellError) -> DetachedShellOutput {
        guard let entry = detached[id] else {
            throw .unknownDetachedProcess(id)
        }
        let limit = max(0, maxBytes ?? entry.defaultMaxBytes)
        let outRead = try readLogPrefix(relativePath: entry.stdoutRelative, maxBytes: limit)
        let errRead = try readLogPrefix(relativePath: entry.stderrRelative, maxBytes: limit)
        let status = entry.box.snapshot
        return DetachedShellOutput(
            stdout: String(decoding: outRead.data, as: UTF8.self),
            stderr: String(decoding: errRead.data, as: UTF8.self),
            stdoutTruncated: outRead.truncated,
            stderrTruncated: errRead.truncated,
            isRunning: !status.done,
            exitCode: status.code
        )
    }

    public func terminateDetached(
        id: UUID,
        gracePeriod: Duration = .milliseconds(200)
    ) async -> Bool {
        guard let entry = detached.removeValue(forKey: id) else { return false }
        await terminateProcessGroup(
            pid: entry.pid,
            pgid: entry.pgid,
            ownGroup: entry.ownGroup,
            box: entry.box,
            gracePeriod: gracePeriod
        )
        return true
    }

    public func terminateAllDetached(gracePeriod: Duration = .milliseconds(200)) async {
        let entries = Array(detached.values)
        detached.removeAll()
        for entry in entries {
            await terminateProcessGroup(
                pid: entry.pid,
                pgid: entry.pgid,
                ownGroup: entry.ownGroup,
                box: entry.box,
                gracePeriod: gracePeriod
            )
        }
    }
}

private extension DetachableShellRunner {
    func spawnProcess(
        request: ShellLaunchRequest,
        stdoutRelative: String,
        stderrRelative: String
    ) throws(DetachableShellError) -> (pid: Int32, pgid: Int32, ownGroup: Bool, box: ProcessCompletionBox) {
        let (executablePath, arguments) = try resolveExecutableAndArgs(request.command)
        let (outHandle, errHandle) = try openLogPair(stdoutRelative: stdoutRelative, stderrRelative: stderrRelative)
        defer {
            try? outHandle.close()
            try? errHandle.close()
        }
        let nullFD = Darwin.open("/dev/null", O_RDONLY | O_CLOEXEC)
        guard nullFD >= 0 else {
            throw .launchFailed("Failed opening /dev/null: \(PosixIO.errnoMessage())")
        }
        defer { Darwin.close(nullFD) }
        let env = Self.scrubbedEnvironment(overrides: request.environmentOverrides)
        let pid = try Self.spawnPosixProcessGroup(
            executablePath: executablePath,
            arguments: arguments,
            environment: env,
            workingDirectory: request.workingDirectory?.path,
            fds: SpawnFileDescriptors(stdin: nullFD, stdout: outHandle.fileDescriptor, stderr: errHandle.fileDescriptor)
        )
        let box = Self.observeProcessExit(pid: pid)
        return (pid, pid, true, box)
    }

    func openLogPair(
        stdoutRelative: String,
        stderrRelative: String
    ) throws(DetachableShellError) -> (FileHandle, FileHandle) {
        do {
            let outHandle = try SessionSecureFileIO.openNewLogFile(root: logRoot, relativePath: stdoutRelative)
            let errHandle = try SessionSecureFileIO.openNewLogFile(root: logRoot, relativePath: stderrRelative)
            return (outHandle, errHandle)
        } catch {
            throw .ioFailure(error)
        }
    }

    func resolveExecutableAndArgs(
        _ command: ShellCommandSpec
    ) throws(DetachableShellError) -> (String, [String]) {
        switch command {
        case .shell(let script):
            guard !script.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
                throw .invalidRequest("Shell command cannot be empty")
            }
            return ("/bin/sh", ["-c", script])
        case .executable(let path, let arguments):
            guard !path.isEmpty, FileManager.default.isExecutableFile(atPath: path) else {
                throw .invalidRequest("Executable not found or not executable: '\(path)'")
            }
            return (path, arguments)
        }
    }

    func awaitExitOrDetach(
        box: ProcessCompletionBox,
        detachAfter: Duration?
    ) async -> RaceWinner {
        guard let detachAfter else {
            return .exited(await box.waitForCompletion())
        }
        return await withTaskGroup(of: RaceWinner.self) { group in
            group.addTask {
                .exited(await box.waitForCompletion())
            }
            group.addTask {
                try? await Task.sleep(for: detachAfter)
                return .detachTimedOut
            }
            let first = await group.next() ?? .detachTimedOut
            group.cancelAll()
            return first
        }
    }

    func readLogPrefix(
        relativePath: String,
        maxBytes: Int
    ) throws(DetachableShellError) -> (data: Data, truncated: Bool) {
        do {
            return try SessionSecureFileIO.readBoundedPrefix(
                root: logRoot,
                relativePath: relativePath,
                maxBytes: maxBytes
            )
        } catch {
            throw .ioFailure(error)
        }
    }

    func terminateProcessGroup(
        pid: Int32,
        pgid: Int32,
        ownGroup: Bool,
        box: ProcessCompletionBox,
        gracePeriod: Duration
    ) async {
        await withTaskCancellationShield {
            guard !box.snapshot.done else { return }
            Self.sendSignal(pid: pid, pgid: pgid, ownGroup: ownGroup, signal: SIGTERM)
            let exitedGracefully = await waitBrieflyForExit(box: box, timeout: gracePeriod)
            if !exitedGracefully {
                Self.sendSignal(pid: pid, pgid: pgid, ownGroup: ownGroup, signal: SIGKILL)
                _ = await waitBrieflyForExit(box: box, timeout: .milliseconds(200))
                box.finish(code: -1)
            }
        }
    }

    func waitBrieflyForExit(box: ProcessCompletionBox, timeout: Duration) async -> Bool {
        if box.snapshot.done { return true }
        return await withTaskGroup(of: Bool.self) { group in
            group.addTask {
                _ = await box.waitForCompletion()
                return true
            }
            group.addTask {
                try? await Task.sleep(for: timeout)
                return false
            }
            let first = await group.next() ?? false
            group.cancelAll()
            return first
        }
    }

    static func sendSignal(pid: Int32, pgid: Int32, ownGroup: Bool, signal: Int32) {
        guard pid > 0 else { return }
        if (ownGroup || pgid == pid), pgid > 0, pgid != Darwin.getpgrp() {
            _ = Darwin.kill(-pgid, signal)
        }
        _ = Darwin.kill(pid, signal)
    }
}

private extension DetachableShellRunner {
    struct SpawnFileDescriptors {
        let stdin: Int32
        let stdout: Int32
        let stderr: Int32
    }

    static func spawnPosixProcessGroup(
        executablePath: String,
        arguments: [String],
        environment: [String: String],
        workingDirectory: String?,
        fds: SpawnFileDescriptors
    ) throws(DetachableShellError) -> Int32 {
        var actions: posix_spawn_file_actions_t?
        guard Darwin.posix_spawn_file_actions_init(&actions) == 0 else {
            throw .launchFailed("posix_spawn_file_actions_init failed")
        }
        defer { _ = Darwin.posix_spawn_file_actions_destroy(&actions) }
        _ = Darwin.posix_spawn_file_actions_adddup2(&actions, fds.stdin, STDIN_FILENO)
        _ = Darwin.posix_spawn_file_actions_adddup2(&actions, fds.stdout, STDOUT_FILENO)
        _ = Darwin.posix_spawn_file_actions_adddup2(&actions, fds.stderr, STDERR_FILENO)
        if let workingDirectory, !workingDirectory.isEmpty {
            _ = Darwin.posix_spawn_file_actions_addchdir(&actions, workingDirectory)
        }

        var attr: posix_spawnattr_t?
        guard Darwin.posix_spawnattr_init(&attr) == 0 else {
            throw .launchFailed("posix_spawnattr_init failed")
        }
        defer { _ = Darwin.posix_spawnattr_destroy(&attr) }
        _ = Darwin.posix_spawnattr_setflags(&attr, Int16(POSIX_SPAWN_SETPGROUP | POSIX_SPAWN_CLOEXEC_DEFAULT))
        _ = Darwin.posix_spawnattr_setpgroup(&attr, 0)

        let argvStrings = [executablePath] + arguments
        let envStrings = environment.sorted { $0.key < $1.key }.map { "\($0.key)=\($0.value)" }
        let argv = makeCStringArray(argvStrings)
        let envp = makeCStringArray(envStrings)
        defer {
            freeCStringArray(argv)
            freeCStringArray(envp)
        }

        var pid: pid_t = 0
        let rc = Darwin.posix_spawn(&pid, executablePath, &actions, &attr, argv, envp)
        guard rc == 0, pid > 0 else {
            throw .launchFailed("posix_spawn failed: \(PosixIO.errnoMessage(rc))")
        }
        return pid
    }

    static func observeProcessExit(pid: Int32) -> ProcessCompletionBox {
        let box = ProcessCompletionBox()
        let source = DispatchSource.makeProcessSource(identifier: pid, eventMask: .exit, queue: nil)
        box.attachExitSource(source)
        source.setEventHandler { [weak box] in
            box?.reapAndFinish(pid: pid, normalize: normalizedExitStatus)
        }
        source.resume()
        box.reapAndFinish(pid: pid, normalize: normalizedExitStatus)
        return box
    }

    static func normalizedExitStatus(_ rawStatus: Int32) -> Int32 {
        let low7 = rawStatus & 0x7F
        if low7 == 0 {
            return (rawStatus >> 8) & 0xFF
        }
        return -low7
    }

    static func makeCStringArray(_ strings: [String]) -> [UnsafeMutablePointer<CChar>?] {
        var result = strings.map { strdup($0) }
        result.append(nil)
        return result
    }

    static func freeCStringArray(_ ptrs: [UnsafeMutablePointer<CChar>?]) {
        for ptr in ptrs {
            if let ptr { Darwin.free(ptr) }
        }
    }
}

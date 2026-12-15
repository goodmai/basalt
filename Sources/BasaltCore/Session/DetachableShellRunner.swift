import Darwin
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
    }

    let state = Mutex(State())

    var snapshot: (done: Bool, code: Int32?) {
        state.withLock { ($0.done, $0.done ? $0.code : nil) }
    }

    func finish(code: Int32) {
        let pending: CheckedContinuation<Int32?, Never>? = state.withLock { s in
            guard !s.done else { return nil }
            s.done = true
            s.code = code
            let cont = s.continuation
            s.continuation = nil
            return cont
        }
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
                let finishedCode: Int32? = state.withLock { s in
                    if s.done { return s.code }
                    s.continuation = continuation
                    return nil
                }
                if let finishedCode { continuation.resume(returning: finishedCode) }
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
        base: [String: String] = ProcessInfo.processInfo.environment,
        overrides: [String: String] = [:]
    ) -> [String: String] {
        var clean: [String: String] = ["PATH": defaultPATH]
        for key in allowedEnvKeys {
            if let value = base[key], !value.isEmpty { clean[key] = value }
        }
        for (key, value) in overrides where !key.isEmpty && !key.contains("=") {
            clean[key] = value
        }
        return clean
    }

    public func run(_ request: ShellLaunchRequest) async throws -> ShellRunOutcome {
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
        let outHandle: FileHandle
        let errHandle: FileHandle
        do {
            outHandle = try SessionSecureFileIO.openNewLogFile(root: logRoot, relativePath: stdoutRelative)
            errHandle = try SessionSecureFileIO.openNewLogFile(root: logRoot, relativePath: stderrRelative)
        } catch {
            throw .ioFailure(error)
        }
        let process = Process()
        process.executableURL = URL(fileURLWithPath: executablePath)
        process.arguments = arguments
        process.currentDirectoryURL = request.workingDirectory
        process.environment = Self.scrubbedEnvironment(overrides: request.environmentOverrides)
        process.standardOutput = outHandle
        process.standardError = errHandle
        process.standardInput = FileHandle.nullDevice
        let box = ProcessCompletionBox()
        process.terminationHandler = { finished in
            box.finish(code: finished.terminationStatus)
        }
        do {
            try process.run()
        } catch {
            try? outHandle.close()
            try? errHandle.close()
            throw .launchFailed(error.localizedDescription)
        }
        try? outHandle.close()
        try? errHandle.close()
        let pid = process.processIdentifier
        let ownGroup = pid > 0 && Darwin.setpgid(pid, pid) == 0
        let pgid = ownGroup ? pid : Darwin.getpgid(pid)
        return (pid, pgid, ownGroup, box)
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

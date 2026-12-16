import BasaltCore
import Darwin
import Dispatch
import Foundation
import Synchronization

public struct SandboxedSubprocessCommand: Sendable, Equatable {
    public let executable: String
    public let arguments: [String]
    public let workingDirectory: URL
    public let environment: [String: String]
    public let timeoutSeconds: Double
    public let maxOutputBytes: Int

    public init(
        executable: String,
        arguments: [String],
        workingDirectory: URL,
        environment: [String: String],
        timeoutSeconds: Double,
        maxOutputBytes: Int
    ) {
        self.executable = executable
        self.arguments = arguments
        self.workingDirectory = workingDirectory
        self.environment = environment
        self.timeoutSeconds = timeoutSeconds
        self.maxOutputBytes = maxOutputBytes
    }
}

public struct SandboxedSubprocessOutput: Sendable, Equatable {
    public let exitCode: Int32?
    public let stdout: String
    public let stderr: String
    public let timedOut: Bool
    public let truncated: Bool

    public init(exitCode: Int32?, stdout: String, stderr: String, timedOut: Bool = false, truncated: Bool = false) {
        self.exitCode = exitCode
        self.stdout = stdout
        self.stderr = stderr
        self.timedOut = timedOut
        self.truncated = truncated
    }
}

public typealias SandboxedSubprocessExecutor = @Sendable (SandboxedSubprocessCommand) async throws -> SandboxedSubprocessOutput

private final class VerifierProcessBox: Sendable {
    struct State {
        var done = false
        var timedOut = false
        var exitCode: Int32?
        var continuations: [UUID: CheckedContinuation<Int32?, Never>] = [:]
        var exitSource: (any DispatchSourceProcess)?
    }

    let state = Mutex(State())

    var isDone: Bool { state.withLock { $0.done } }
    var isTimedOut: Bool { state.withLock { $0.timedOut } }

    func attachExitSource(_ source: any DispatchSourceProcess) {
        let shouldCancel = state.withLock { s -> Bool in
            if s.done { return true }
            s.exitSource = source
            return false
        }
        if shouldCancel { source.cancel() }
    }

    func markTimedOut() {
        state.withLock { if !$0.done { $0.timedOut = true } }
    }

    func reapAndFinish(pid: Int32) {
        var status: Int32 = 0
        let waited = Darwin.waitpid(pid, &status, WNOHANG)
        if waited == pid {
            let low7 = status & 0x7F
            let normalized = low7 == 0 ? ((status >> 8) & 0xFF) : -low7
            finish(code: normalized)
        } else if waited < 0 && errno == ECHILD {
            finish(code: -1)
        }
    }

    func finish(code: Int32?) {
        let (pending, source) = state.withLock { s -> ([CheckedContinuation<Int32?, Never>], (any DispatchSourceProcess)?) in
            guard !s.done else { return ([], nil) }
            s.done = true
            s.exitCode = code
            let waiters = Array(s.continuations.values)
            s.continuations.removeAll()
            let src = s.exitSource
            s.exitSource = nil
            return (waiters, src)
        }
        source?.cancel()
        for waiter in pending { waiter.resume(returning: code) }
    }

    func waitForCompletion() async -> Int32? {
        let id = UUID()
        return await withTaskCancellationHandler {
            await withCheckedContinuation { cont in
                let resolved: (Bool, Int32?) = state.withLock { s in
                    if s.done { return (true, s.exitCode) }
                    s.continuations[id] = cont
                    return (false, nil)
                }
                if resolved.0 { cont.resume(returning: resolved.1) }
            }
        } onCancel: {
            let cancelled = state.withLock { $0.continuations.removeValue(forKey: id) }
            cancelled?.resume(returning: nil)
        }
    }
}

public actor SandboxedFormalVerifierActor {
    public static let shared = SandboxedFormalVerifierActor()
    public static let sandboxExecPath = "/usr/bin/sandbox-exec"
    private static let allowedEnvKeys = ["HOME", "USER", "LANG", "LC_ALL", "CARGO_HOME", "RUSTUP_HOME", "ELAN_HOME"]
    private static let defaultSearchDirs = ["/opt/homebrew/bin", "/usr/local/bin", "/usr/bin", "/bin"]

    public let sandboxRoot: URL
    private let toolSearchPaths: [String]?
    private let sandboxExecutablePath: String
    private let executor: SandboxedSubprocessExecutor

    public init(
        sandboxRoot: URL? = nil,
        toolSearchPaths: [String]? = nil,
        sandboxExecutablePath: String = SandboxedFormalVerifierActor.sandboxExecPath,
        executor: SandboxedSubprocessExecutor? = nil
    ) {
        self.sandboxRoot = sandboxRoot ?? FileManager.default.temporaryDirectory.appendingPathComponent("basalt-formal-verify", isDirectory: true)
        self.toolSearchPaths = toolSearchPaths
        self.sandboxExecutablePath = sandboxExecutablePath
        self.executor = executor ?? SandboxedFormalVerifierActor.liveExecutor
    }

    public func verify(_ request: VerificationRequest) async throws -> VerificationResult {
        try Task.checkCancellation()
        let validated = try request.validated()
        let cheatViolations = collectCheatViolations(for: validated)
        if !cheatViolations.isEmpty {
            return makeCheatErrorResult(request: validated, violations: cheatViolations)
        }
        guard let toolPath = resolveExecutable(for: validated.backend),
              FileManager.default.isExecutableFile(atPath: sandboxExecutablePath) else {
            return makeUnavailableResult(request: validated)
        }
        let session = try prepareIsolatedRunDirectory(for: validated)
        defer { try? FileManager.default.removeItem(at: session.sessionDir) }
        let readRoots = Self.toolchainReadRoots(for: toolPath)
        let profile = try SeatbeltProfileBuilder.build(sandboxDirectory: session.workDir, extraReadRoots: readRoots)
        let toolArgs = validated.backend.invocationArguments(
            entryFile: validated.resolvedEntryFileName,
            outputDir: session.workDir.path,
            allowUnsafeCode: validated.allowUnsafeCode,
            extraArguments: validated.extraArguments
        )
        let command = SandboxedSubprocessCommand(
            executable: sandboxExecutablePath,
            arguments: SeatbeltProfileBuilder.sandboxExecArguments(profile: profile, executable: toolPath, arguments: toolArgs),
            workingDirectory: session.workDir,
            environment: Self.scrubbedEnvironment(sandboxDir: session.workDir, searchPaths: resolvedSearchPaths()),
            timeoutSeconds: validated.timeoutSeconds,
            maxOutputBytes: validated.maxOutputBytes
        )
        let started = ContinuousClock.now
        let output = try await executor(command)
        try Task.checkCancellation()
        return classifyOutput(output, request: validated, durationMs: elapsedMilliseconds(since: started))
    }
}

extension SandboxedFormalVerifierActor {
    public static func scrubbedEnvironment(
        base: [String: String]? = nil,
        sandboxDir: URL,
        searchPaths: [String]? = nil
    ) -> [String: String] {
        let envSource = base ?? BasaltEnvironment.live.filtered(keys: Set(allowedEnvKeys + ["PATH"]))
        var clean: [String: String] = [
            "TMPDIR": sandboxDir.path, "TEMP": sandboxDir.path, "TMP": sandboxDir.path, "NO_COLOR": "1",
        ]
        for key in allowedEnvKeys {
            if let value = envSource[key], !value.isEmpty { clean[key] = value }
        }
        clean["PATH"] = (searchPaths ?? defaultSearchPaths(from: envSource)).joined(separator: ":")
        return clean
    }

    public static func defaultSearchPaths(from base: [String: String]? = nil) -> [String] {
        let env = base ?? BasaltEnvironment.live.filtered(keys: ["HOME", "PATH"])
        var dirs: [String] = []
        if let rawPath = env["PATH"], !rawPath.isEmpty {
            dirs.append(contentsOf: rawPath.split(separator: ":").map(String.init))
        }
        if let home = env["HOME"], !home.isEmpty {
            dirs.append(contentsOf: [
                "\(home)/.cargo/bin", "\(home)/.elan/bin", "\(home)/.foundry/bin", "\(home)/.local/share/mise/shims",
            ])
        }
        dirs.append(contentsOf: defaultSearchDirs)
        var seen: Set<String> = []
        return dirs.filter { $0.hasPrefix("/") && !seen.contains($0) && seen.insert($0).inserted }
    }

    public static func toolchainReadRoots(for executablePath: String, baseEnv: [String: String]? = nil) -> [String] {
        let env = baseEnv ?? BasaltEnvironment.live.filtered(keys: ["HOME", "CARGO_HOME", "RUSTUP_HOME", "ELAN_HOME"])
        var roots: [String] = [URL(fileURLWithPath: executablePath).deletingLastPathComponent().deletingLastPathComponent().path]
        if let home = env["HOME"], !home.isEmpty {
            roots.append(contentsOf: ["\(home)/.rustup", "\(home)/.cargo", "\(home)/.elan", "\(home)/.foundry", "\(home)/.local/share/mise"])
        }
        for key in ["CARGO_HOME", "RUSTUP_HOME", "ELAN_HOME"] {
            if let val = env[key], val.hasPrefix("/") { roots.append(val) }
        }
        var seen: Set<String> = []
        return roots.filter { $0.hasPrefix("/") && FileManager.default.fileExists(atPath: $0) && seen.insert($0).inserted }
    }

    public func resolveExecutable(for backend: FormalVerifierBackend) -> String? {
        for candidate in backend.executableCandidates {
            for dir in resolvedSearchPaths() where dir.hasPrefix("/") {
                let path = URL(fileURLWithPath: dir, isDirectory: true).appendingPathComponent(candidate).path
                if FileManager.default.isExecutableFile(atPath: path) { return path }
            }
        }
        return nil
    }

    private func resolvedSearchPaths() -> [String] {
        toolSearchPaths ?? Self.defaultSearchPaths()
    }

    private func collectCheatViolations(for request: VerificationRequest) -> [CheatGuardViolation] {
        var hits = FormalProofCheatGuard.inspect(source: request.source, backend: request.backend, allowUnsafeCode: request.allowUnsafeCode)
        hits.append(contentsOf: FormalProofCheatGuard.inspectFiles(request.additionalFiles, backend: request.backend, allowUnsafeCode: request.allowUnsafeCode))
        return hits
    }

    private func prepareIsolatedRunDirectory(for request: VerificationRequest) throws(FormalVerificationError) -> (sessionDir: URL, workDir: URL) {
        let canonicalRoot: URL
        do throws(SessionFileError) {
            canonicalRoot = try SessionSecureFileIO.ensureDirectory(at: sandboxRoot, permissions: 0o700)
        } catch {
            throw mapSessionError(error)
        }
        let sessionURL = canonicalRoot.appendingPathComponent("run-\(UUID().uuidString)", isDirectory: true)
        do throws(SessionFileError) {
            let canonicalSession = try SessionSecureFileIO.ensureDirectory(at: sessionURL, permissions: 0o700)
            let workDir = try SessionSecureFileIO.ensureDirectory(at: canonicalSession.appendingPathComponent("work", isDirectory: true), permissions: 0o700)
            try SessionSecureFileIO.writeAtomicFile(root: workDir, relativePath: request.resolvedEntryFileName, data: Data(request.source.utf8))
            for path in request.additionalFiles.keys.sorted() {
                if let content = request.additionalFiles[path] {
                    try SessionSecureFileIO.writeAtomicFile(root: workDir, relativePath: path, data: Data(content.utf8))
                }
            }
            return (canonicalSession, workDir)
        } catch {
            try? FileManager.default.removeItem(at: sessionURL)
            throw mapSessionError(error)
        }
    }

    private func mapSessionError(_ error: SessionFileError) -> FormalVerificationError {
        switch error {
        case .symlinkBlocked, .pathEscapesRoot, .invalidPath: .sandboxViolation(error.localizedDescription)
        default: .ioFailure(error.localizedDescription)
        }
    }

    private func makeCheatErrorResult(request: VerificationRequest, violations: [CheatGuardViolation]) -> VerificationResult {
        let details = VerificationReportDetails(backend: request.backend, tier: request.tier, durationMs: 0)
        let rules = violations.map { "\($0.rule)@line \($0.line)" }.joined(separator: ", ")
        return .compileError(VerificationDiagnostic(details: details, message: "Cheat guard rejected submission: \(rules)", cheatViolations: violations))
    }

    private func makeUnavailableResult(request: VerificationRequest) -> VerificationResult {
        let details = VerificationReportDetails(backend: request.backend, tier: request.tier, durationMs: 0)
        let bins = request.backend.executableCandidates.joined(separator: "/")
        return .unavailable(VerificationDiagnostic(details: details, message: "Verifier toolchain '\(bins)' or sandbox-exec is unavailable"))
    }

    private func classifyOutput(_ output: SandboxedSubprocessOutput, request: VerificationRequest, durationMs: Int) -> VerificationResult {
        let details = VerificationReportDetails(
            backend: request.backend, tier: request.tier, durationMs: durationMs, exitCode: output.exitCode,
            output: VerificationProcessOutput(stdout: output.stdout, stderr: output.stderr, truncated: output.truncated)
        )
        if output.timedOut {
            return .timeout(VerificationDiagnostic(details: details, message: "Verification timed out after \(request.timeoutSeconds)s"))
        }
        if output.exitCode == 0 { return .verified(details) }
        let counterexamples = FormalCounterexampleExtractor.extract(backend: request.backend, stdout: output.stdout, stderr: output.stderr)
        if !counterexamples.isEmpty {
            return .counterexample(CounterexampleReport(details: details, counterexamples: counterexamples, reason: counterexamples[0].summary))
        }
        let msg = firstNonEmptyLine(output.stderr) ?? firstNonEmptyLine(output.stdout) ?? "Verification failed with exit code \(output.exitCode ?? -1)"
        return .compileError(VerificationDiagnostic(details: details, message: msg))
    }

    private func firstNonEmptyLine(_ text: String) -> String? {
        text.split(whereSeparator: \.isNewline).map { $0.trimmingCharacters(in: .whitespaces) }.first { !$0.isEmpty }.map { String($0.prefix(200)) }
    }

    private func elapsedMilliseconds(since start: ContinuousClock.Instant) -> Int {
        let d = start.duration(to: .now)
        return max(0, Int(d.components.seconds * 1000) + Int(d.components.attoseconds / 1_000_000_000_000_000))
    }
}

private extension SandboxedFormalVerifierActor {
    struct SpawnFileDescriptors {
        let stdin: Int32
        let stdout: Int32
        let stderr: Int32
    }

    static let liveExecutor: SandboxedSubprocessExecutor = { command in
        let parentDir = command.workingDirectory.deletingLastPathComponent()
        let outRel = "stdout-\(UUID().uuidString).log"
        let errRel = "stderr-\(UUID().uuidString).log"
        let logRoot = try SessionSecureFileIO.ensureDirectory(at: parentDir, permissions: 0o700)
        let pid: Int32
        let box: VerifierProcessBox
        do {
            let outHandle = try SessionSecureFileIO.openNewLogFile(root: logRoot, relativePath: outRel)
            let errHandle = try SessionSecureFileIO.openNewLogFile(root: logRoot, relativePath: errRel)
            defer {
                try? outHandle.close()
                try? errHandle.close()
            }
            let nullFD = Darwin.open("/dev/null", O_RDONLY | O_CLOEXEC)
            guard nullFD >= 0 else {
                throw FormalVerificationError.ioFailure("Failed opening /dev/null: \(PosixIO.errnoMessage())")
            }
            defer { Darwin.close(nullFD) }
            pid = try spawnPosixProcessGroup(
                executablePath: command.executable, arguments: command.arguments,
                environment: command.environment, workingDirectory: command.workingDirectory.path,
                fds: SpawnFileDescriptors(stdin: nullFD, stdout: outHandle.fileDescriptor, stderr: errHandle.fileDescriptor)
            )
            box = observeProcessExit(pid: pid)
        }
        defer {
            try? FileManager.default.removeItem(at: logRoot.appendingPathComponent(outRel))
            try? FileManager.default.removeItem(at: logRoot.appendingPathComponent(errRel))
        }
        let code = await waitForExitOrTimeout(pid: pid, box: box, timeoutSeconds: command.timeoutSeconds)
        try Task.checkCancellation()
        let outRead = try SessionSecureFileIO.readBoundedPrefix(root: logRoot, relativePath: outRel, maxBytes: command.maxOutputBytes)
        let errRead = try SessionSecureFileIO.readBoundedPrefix(root: logRoot, relativePath: errRel, maxBytes: command.maxOutputBytes)
        return SandboxedSubprocessOutput(
            exitCode: code,
            stdout: String(decoding: outRead.data, as: UTF8.self),
            stderr: String(decoding: errRead.data, as: UTF8.self),
            timedOut: box.isTimedOut,
            truncated: outRead.truncated || errRead.truncated
        )
    }

    static func spawnPosixProcessGroup(
        executablePath: String, arguments: [String], environment: [String: String],
        workingDirectory: String, fds: SpawnFileDescriptors
    ) throws(FormalVerificationError) -> Int32 {
        var actions: posix_spawn_file_actions_t?
        guard Darwin.posix_spawn_file_actions_init(&actions) == 0 else {
            throw .ioFailure("posix_spawn_file_actions_init failed")
        }
        defer { _ = Darwin.posix_spawn_file_actions_destroy(&actions) }
        _ = Darwin.posix_spawn_file_actions_adddup2(&actions, fds.stdin, STDIN_FILENO)
        _ = Darwin.posix_spawn_file_actions_adddup2(&actions, fds.stdout, STDOUT_FILENO)
        _ = Darwin.posix_spawn_file_actions_adddup2(&actions, fds.stderr, STDERR_FILENO)
        _ = Darwin.posix_spawn_file_actions_addchdir(&actions, workingDirectory)

        var attr: posix_spawnattr_t?
        guard Darwin.posix_spawnattr_init(&attr) == 0 else {
            throw .ioFailure("posix_spawnattr_init failed")
        }
        defer { _ = Darwin.posix_spawnattr_destroy(&attr) }
        _ = Darwin.posix_spawnattr_setflags(&attr, Int16(POSIX_SPAWN_SETPGROUP | POSIX_SPAWN_CLOEXEC_DEFAULT))
        _ = Darwin.posix_spawnattr_setpgroup(&attr, 0)

        var argv = ([executablePath] + arguments).map { strdup($0) }
        argv.append(nil)
        var envp = environment.sorted { $0.key < $1.key }.map { strdup("\($0.key)=\($0.value)") }
        envp.append(nil)
        defer {
            for ptr in argv where ptr != nil { Darwin.free(ptr) }
            for ptr in envp where ptr != nil { Darwin.free(ptr) }
        }
        var pid: pid_t = 0
        let rc = Darwin.posix_spawn(&pid, executablePath, &actions, &attr, argv, envp)
        guard rc == 0, pid > 0 else {
            throw .ioFailure("posix_spawn failed: \(PosixIO.errnoMessage(rc))")
        }
        return pid
    }

    static func observeProcessExit(pid: Int32) -> VerifierProcessBox {
        let box = VerifierProcessBox()
        let source = DispatchSource.makeProcessSource(identifier: pid, eventMask: .exit, queue: nil)
        box.attachExitSource(source)
        source.setEventHandler { [weak box] in box?.reapAndFinish(pid: pid) }
        source.resume()
        box.reapAndFinish(pid: pid)
        return box
    }

    static func waitForExitOrTimeout(pid: Int32, box: VerifierProcessBox, timeoutSeconds: Double) async -> Int32? {
        let exitCode = await withTaskCancellationHandler {
            await withTaskGroup(of: Int32?.self) { group in
                group.addTask { await box.waitForCompletion() }
                group.addTask {
                    try? await Task.sleep(for: .seconds(timeoutSeconds))
                    if !Task.isCancelled && !box.isDone {
                        box.markTimedOut()
                        await terminateProcessGroup(pid: pid, box: box)
                    }
                    return nil
                }
                let first = await group.next() ?? nil
                group.cancelAll()
                return first
            }
        } onCancel: {
            signalProcessGroup(pid: pid, signal: SIGTERM)
        }
        if (Task.isCancelled || box.isTimedOut) && !box.isDone {
            await terminateProcessGroup(pid: pid, box: box)
        }
        return exitCode
    }

    static func terminateProcessGroup(pid: Int32, box: VerifierProcessBox) async {
        await withTaskCancellationShield {
            guard !box.isDone else { return }
            signalProcessGroup(pid: pid, signal: SIGTERM)
            let exited = await waitBriefly(box: box, delay: .milliseconds(150))
            if !exited {
                signalProcessGroup(pid: pid, signal: SIGKILL)
                _ = await waitBriefly(box: box, delay: .milliseconds(150))
                box.reapAndFinish(pid: pid)
                box.finish(code: -1)
            }
        }
    }

    static func waitBriefly(box: VerifierProcessBox, delay: Duration) async -> Bool {
        if box.isDone { return true }
        return await withTaskGroup(of: Bool.self) { group in
            group.addTask { _ = await box.waitForCompletion(); return true }
            group.addTask { try? await Task.sleep(for: delay); return false }
            let first = await group.next() ?? false
            group.cancelAll()
            return first
        }
    }

    static func signalProcessGroup(pid: Int32, signal: Int32) {
        guard pid > 0 else { return }
        let pgid = Darwin.getpgid(pid)
        if pgid == pid, pgid != Darwin.getpgrp() {
            _ = Darwin.kill(-pgid, signal)
        }
        _ = Darwin.kill(pid, signal)
    }
}

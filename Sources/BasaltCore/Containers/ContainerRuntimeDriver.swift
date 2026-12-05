import Darwin
import Foundation
import Synchronization

public enum ContainerRuntimeKind: String, Codable, Sendable, CaseIterable {
    case auto
    case appleContainer = "apple-container"
    case docker
    case podman

    public var executableName: String {
        switch self {
        case .auto, .appleContainer: "container"
        case .docker: "docker"
        case .podman: "podman"
        }
    }

    public static let preferredOrder: [ContainerRuntimeKind] = [.appleContainer, .docker, .podman]
}

public enum ContainerNetworkPolicy: String, Codable, Sendable, CaseIterable {
    case none
    case bridge
    case host
}

public struct ContainerMount: Codable, Sendable, Equatable {
    public var hostPath: String
    public var containerPath: String
    public var readOnly: Bool

    public init(hostPath: String, containerPath: String, readOnly: Bool = true) {
        self.hostPath = hostPath
        self.containerPath = containerPath
        self.readOnly = readOnly
    }

    public var volumeFlagValue: String {
        readOnly ? "\(hostPath):\(containerPath):ro" : "\(hostPath):\(containerPath)"
    }
}

public struct ContainerRuntimeProbeResult: Codable, Sendable, Equatable {
    public var kind: ContainerRuntimeKind
    public var executablePath: String
    public var version: String?
    public var healthy: Bool
    public var diagnostic: String?
}

public struct ContainerLaunchSpec: Sendable, Equatable {
    public var name: String
    public var image: ContainerImageRef
    public var command: [String]
    public var readOnlyMounts: [ContainerMount]
    public var memoryLimitMB: Int
    public var cpuCores: Int
    public var network: ContainerNetworkPolicy

    public init(
        name: String,
        image: ContainerImageRef,
        command: [String] = [],
        readOnlyMounts: [ContainerMount] = [],
        memoryLimitMB: Int = 1024
    ) {
        self.name = name
        self.image = image
        self.command = command
        self.readOnlyMounts = readOnlyMounts
        self.memoryLimitMB = max(256, memoryLimitMB)
        self.cpuCores = 2
        self.network = .none
    }
}

public struct ContainerExecutionResult: Sendable, Equatable {
    public var exitCode: Int32
    public var stdout: String
    public var stderr: String
    public var runtime: ContainerRuntimeKind
}

public enum ContainerRuntimeError: Error, Sendable, LocalizedError, Equatable {
    case noRuntimeAvailable(String)
    case runtimeUnhealthy(ContainerRuntimeKind, String)
    case missingCredential(String)
    case launchFailed(runtime: ContainerRuntimeKind, exitCode: Int32, stderr: String)

    public var errorDescription: String? {
        switch self {
        case .noRuntimeAvailable(let detail):
            detail
        case .runtimeUnhealthy(let kind, let reason):
            "Container runtime '\(kind.rawValue)' is unavailable: \(reason)"
        case .missingCredential(let msg):
            msg
        case .launchFailed(let kind, let code, let stderr):
            "Container exited with status \(code) on \(kind.rawValue): \(stderr)"
        }
    }
}

public enum ContainerMemoryBudget {
    public static func cappedMemoryMB(
        requestedMB: Int?,
        mlxReservedBytes: Int64 = 0,
        resources: SystemProfiler.SystemResources
    ) -> Int {
        let metalBudget = MemoryEvaluator.memoryBudget(resources).rawValue
        let effectiveMLXReserve = max(metalBudget, mlxReservedBytes)
        let hostReserve: Int64 = 2 * 1024 * 1024 * 1024
        let rawHeadroom = max(Int64(512 * 1024 * 1024), resources.totalRAM - max(effectiveMLXReserve, hostReserve))
        let maxContainerMB = max(256, Int(rawHeadroom / (1024 * 1024)))
        if let requestedMB {
            return max(256, min(requestedMB, maxContainerMB))
        }
        return min(4096, maxContainerMB)
    }
}

public enum ContainerRuntimeCommandBuilder {
    public static let remediationMessage =
        "No container runtime found. Install Apple's container CLI (`brew install --cask container`), Docker Desktop, or Podman."

    public static func detectExecutable(
        requested: ContainerRuntimeKind,
        lookup: (String) -> String? = defaultExecutableLookup
    ) -> (kind: ContainerRuntimeKind, path: String)? {
        let candidates = requested == .auto ? ContainerRuntimeKind.preferredOrder : [requested]
        for candidate in candidates {
            if let path = lookup(candidate.executableName) {
                return (candidate, path)
            }
        }
        return nil
    }

    public static func loginArguments(runtime: ContainerRuntimeKind, registry: String, username: String) -> [String] {
        switch runtime {
        case .auto, .appleContainer:
            ["registry", "login", registry, "--username", username, "--password-stdin"]
        case .docker, .podman:
            ["login", registry, "--username", username, "--password-stdin"]
        }
    }

    public static func runArguments(
        runtime: ContainerRuntimeKind,
        spec: ContainerLaunchSpec,
        environment: [String: String] = [:]
    ) -> [String] {
        var args = [
            "run", "--rm",
            "--name", spec.name,
            "--cpus", "\(max(1, spec.cpuCores))",
            "--memory", "\(max(256, spec.memoryLimitMB))m",
            "--network", spec.network.rawValue,
        ]
        for mount in spec.readOnlyMounts {
            args += ["--volume", mount.volumeFlagValue]
        }
        for key in environment.keys.sorted() {
            if let value = environment[key] {
                args += ["--env", "\(key)=\(value)"]
            }
        }
        args.append(spec.image.canonical)
        args.append(contentsOf: spec.command)
        if runtime == .docker || runtime == .podman {
            return args
        }
        return args
    }

    public static func stopArguments(runtime: ContainerRuntimeKind, name: String) -> [String] {
        switch runtime {
        case .auto, .appleContainer:
            ["delete", "--force", name]
        case .docker, .podman:
            ["rm", "-f", name]
        }
    }

    public static func healthArguments(runtime: ContainerRuntimeKind) -> [String] {
        switch runtime {
        case .auto, .appleContainer:
            ["system", "status"]
        case .docker, .podman:
            ["info", "--format", "{{.ServerVersion}}"]
        }
    }

    public static func defaultExecutableLookup(_ name: String) -> String? {
        let searchPaths = (ProcessInfo.processInfo.environment["PATH"] ?? "")
            .split(separator: ":").map(String.init) + ["/opt/homebrew/bin", "/usr/local/bin", "/usr/bin"]
        for dir in searchPaths where !dir.isEmpty {
            let full = URL(fileURLWithPath: dir).appendingPathComponent(name).path
            if FileManager.default.isExecutableFile(atPath: full) {
                return full
            }
        }
        return nil
    }
}

public protocol ContainerRuntimeDriving: Sendable {
    func probe(requested: ContainerRuntimeKind) async -> [ContainerRuntimeProbeResult]
    func login(registry: String, username: String, token: String, runtime: ContainerRuntimeKind) async throws -> ContainerRuntimeKind
    func run(spec: ContainerLaunchSpec, environment: [String: String], runtime: ContainerRuntimeKind) async throws -> ContainerExecutionResult
    func stop(name: String, runtime: ContainerRuntimeKind) async
}

public actor ContainerRuntimeDriver: ContainerRuntimeDriving {
    public init() {}

    public func probe(requested: ContainerRuntimeKind = .auto) async -> [ContainerRuntimeProbeResult] {
        let targets = requested == .auto ? ContainerRuntimeKind.preferredOrder : [requested]
        var results: [ContainerRuntimeProbeResult] = []
        for kind in targets {
            guard let path = ContainerRuntimeCommandBuilder.defaultExecutableLookup(kind.executableName) else {
                results.append(ContainerRuntimeProbeResult(
                    kind: kind, executablePath: "", version: nil, healthy: false,
                    diagnostic: "\(kind.executableName) binary not found on PATH"
                ))
                continue
            }
            let healthArgs = ContainerRuntimeCommandBuilder.healthArguments(runtime: kind)
            let reply = try? await Self.execute(executable: path, arguments: healthArgs, stdinData: nil)
            let ok = reply?.code == 0
            let version = reply?.stdout.trimmingCharacters(in: .whitespacesAndNewlines)
            results.append(ContainerRuntimeProbeResult(
                kind: kind, executablePath: path, version: ok && version?.isEmpty == false ? version : nil,
                healthy: ok, diagnostic: ok ? nil : (reply?.stderr.trimmingCharacters(in: .whitespacesAndNewlines) ?? "daemon not responding")
            ))
        }
        return results
    }

    public func resolveHealthyRuntime(requested: ContainerRuntimeKind = .auto) async throws -> (kind: ContainerRuntimeKind, path: String) {
        let probes = await probe(requested: requested)
        if let healthy = probes.first(where: \.healthy) {
            return (healthy.kind, healthy.executablePath)
        }
        if let installed = probes.first(where: { !$0.executablePath.isEmpty }) {
            throw ContainerRuntimeError.runtimeUnhealthy(installed.kind, installed.diagnostic ?? "service stopped")
        }
        throw ContainerRuntimeError.noRuntimeAvailable(ContainerRuntimeCommandBuilder.remediationMessage)
    }

    public func login(
        registry: String = ContainerImageRef.defaultHuggingFaceRegistry,
        username: String = "hf",
        token: String,
        runtime: ContainerRuntimeKind = .auto
    ) async throws -> ContainerRuntimeKind {
        guard !token.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            throw ContainerRuntimeError.missingCredential("Missing Hugging Face token for container registry login.")
        }
        let resolved = try await resolveHealthyRuntime(requested: runtime)
        let args = ContainerRuntimeCommandBuilder.loginArguments(runtime: resolved.kind, registry: registry, username: username)
        let reply = try await Self.execute(executable: resolved.path, arguments: args, stdinData: Data("\(token)\n".utf8))
        guard reply.code == 0 else {
            throw ContainerRuntimeError.launchFailed(runtime: resolved.kind, exitCode: reply.code, stderr: reply.stderr)
        }
        return resolved.kind
    }

    public func run(
        spec: ContainerLaunchSpec,
        environment: [String: String] = [:],
        runtime: ContainerRuntimeKind = .auto
    ) async throws -> ContainerExecutionResult {
        let resolved = try await resolveHealthyRuntime(requested: runtime)
        let args = ContainerRuntimeCommandBuilder.runArguments(runtime: resolved.kind, spec: spec, environment: environment)
        defer {
            await withTaskCancellationShield {
                await self.stop(name: spec.name, runtime: resolved.kind)
            }
        }
        let reply = try await Self.execute(executable: resolved.path, arguments: args, stdinData: nil)
        return ContainerExecutionResult(exitCode: reply.code, stdout: reply.stdout, stderr: reply.stderr, runtime: resolved.kind)
    }

    public func stop(name: String, runtime: ContainerRuntimeKind = .auto) async {
        guard let found = ContainerRuntimeCommandBuilder.detectExecutable(requested: runtime) else { return }
        let args = ContainerRuntimeCommandBuilder.stopArguments(runtime: found.kind, name: name)
        _ = try? await Self.execute(executable: found.path, arguments: args, stdinData: nil)
    }

    private struct ProcessOutput: Sendable {
        var code: Int32
        var stdout: String
        var stderr: String
    }

    private final class StateBox: Sendable {
        let state = Mutex<(continuation: CheckedContinuation<Int32, Never>?, done: Bool, code: Int32)>((nil, false, -1))
        let stdout = Mutex(Data())
        let stderr = Mutex(Data())
    }

    private static func execute(executable: String, arguments: [String], stdinData: Data?) async throws -> ProcessOutput {
        let process = Process()
        process.executableURL = URL(fileURLWithPath: executable)
        process.arguments = arguments
        let outPipe = Pipe()
        let errPipe = Pipe()
        let inPipe = stdinData != nil ? Pipe() : nil
        process.standardOutput = outPipe
        process.standardError = errPipe
        process.standardInput = inPipe ?? FileHandle.nullDevice
        let box = StateBox()
        outPipe.fileHandleForReading.readabilityHandler = { handle in
            let chunk = handle.availableData
            if !chunk.isEmpty { box.stdout.withLock { $0.append(chunk) } }
        }
        errPipe.fileHandleForReading.readabilityHandler = { handle in
            let chunk = handle.availableData
            if !chunk.isEmpty { box.stderr.withLock { $0.append(chunk) } }
        }
        process.terminationHandler = { finished in
            let code = finished.terminationStatus
            let cont: CheckedContinuation<Int32, Never>? = box.state.withLock { state in
                state.done = true
                state.code = code
                let pending = state.continuation
                state.continuation = nil
                return pending
            }
            cont?.resume(returning: code)
        }
        try process.run()
        if let stdinData, let inPipe {
            inPipe.fileHandleForWriting.write(stdinData)
            try? inPipe.fileHandleForWriting.close()
        }
        let pid = process.processIdentifier
        let exitCode = await withTaskCancellationHandler {
            await withCheckedContinuation { continuation in
                let finishedCode: Int32? = box.state.withLock { state in
                    if state.done { return state.code }
                    state.continuation = continuation
                    return nil
                }
                if let finishedCode { continuation.resume(returning: finishedCode) }
            }
        } onCancel: {
            if pid > 0 { kill(pid, SIGTERM) }
        }
        outPipe.fileHandleForReading.readabilityHandler = nil
        errPipe.fileHandleForReading.readabilityHandler = nil
        let remOut = outPipe.fileHandleForReading.readDataToEndOfFile()
        let remErr = errPipe.fileHandleForReading.readDataToEndOfFile()
        box.stdout.withLock { $0.append(remOut) }
        box.stderr.withLock { $0.append(remErr) }
        let stdoutStr = box.stdout.withLock { String(decoding: $0, as: UTF8.self) }
        let stderrStr = box.stderr.withLock { String(decoding: $0, as: UTF8.self) }
        return ProcessOutput(code: exitCode, stdout: stdoutStr, stderr: stderrStr)
    }
}

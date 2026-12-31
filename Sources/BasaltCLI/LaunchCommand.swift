import ArgumentParser
import BasaltCore
import Foundation

struct LaunchCommand: AsyncParsableCommand {
    static let configuration = CommandConfiguration(
        commandName: "launch",
        abstract: "Launch a coding agent pre-configured against a local Basalt server (claude, codex, codex_app, opencode, copilot, vibe, openclaw, hermes, pi)"
    )

    @Argument(help: "Coding agent target: claude | codex | codex_app | opencode | copilot | vibe | openclaw | hermes | pi")
    var agent: String

    @Option(name: .long, help: "Basalt server host (default: 127.0.0.1)")
    var host: String?

    @Option(name: .shortAndLong, help: "Basalt server port (default: 8080)")
    var port: Int?

    @Flag(name: .long, help: "Connect over HTTPS/TLS")
    var tls: Bool = false

    @Option(name: .long, help: "API key / auth token (defaults to BASALT_API_KEY or 'local')")
    var apiKey: String?

    @Option(name: .shortAndLong, help: "Default model ID to pass to the coding agent")
    var model: String?

    @Option(name: .customLong("probe-timeout"), help: "Readiness probe timeout in seconds (default: 2.0)")
    var probeTimeout: Double = 2.0

    @Flag(name: .customLong("dry-run"), help: "Show the executable, argument count, environment names and catalog path without launching")
    var dryRun: Bool = false

    @Flag(name: .customLong("skip-probe"), help: "Skip live TCP + HTTP /health readiness check")
    var skipProbe: Bool = false

    @Argument(parsing: .allUnrecognized, help: "Agent arguments. Start them with -- to pass options that share names with Basalt flags.")
    var passthrough: [String] = []

    var agentArguments: [String] {
        passthrough.first == "--" ? Array(passthrough.dropFirst()) : passthrough
    }

    func validate() throws {
        guard CodingAgentTarget(rawValue: agent.lowercased()) != nil else {
            let allowed = CodingAgentTarget.allCases.map(\.rawValue).joined(separator: ", ")
            throw ValidationError("Unknown agent. Supported targets: \(allowed)")
        }
        if let port, !(1 ... 65_535).contains(port) {
            throw ValidationError("--port must be in 1...65535, got \(port)")
        }
        guard probeTimeout.isFinite, probeTimeout > 0, probeTimeout <= 60 else {
            throw ValidationError("--probe-timeout must be in (0, 60]")
        }
    }

    func serverHost(in env: BasaltEnvironment) throws -> String {
        try NetworkSettings.validHost(host ?? env.string(.launchHost) ?? "127.0.0.1")
    }

    mutating func run() async throws {
        guard let target = CodingAgentTarget(rawValue: agent.lowercased()) else {
            throw ExitCode.failure
        }
        let env = BasaltEnvironment.live
        let resolvedHost = try serverHost(in: env)
        let resolvedPort = port ?? env.optionalInt(.launchPort, in: 1 ... 65_535) ?? (tls ? 8443 : 8080)
        let resolvedKey = apiKey ?? env.apiKey ?? "local"
        let cachedModels = ModelCache.localModels().map(\.id)
        let selectedModel = model ?? cachedModels.first ?? "basalt"

        if !skipProbe {
            let probe = await ServerReadinessProbe.probe(
                host: resolvedHost,
                port: resolvedPort,
                useTLS: tls,
                timeoutSeconds: probeTimeout
            )
            if !probe.isReady {
                fputs("Error: Basalt server is not ready at \(resolvedHost):\(resolvedPort) (\(probe)). Start it with `basalt serve`.\n", stderr)
                throw ExitCode.failure
            }
        }

        let endpoint = LauncherEndpointConfig(
            host: resolvedHost,
            port: resolvedPort,
            useTLS: tls,
            apiKey: resolvedKey,
            defaultModel: selectedModel,
            catalogModels: cachedModels
        )
        let plan = LauncherPlan.build(target: target, endpoint: endpoint, extraArgs: agentArguments)
        let catalogURL = FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent(".basalt/launchers/\(target.rawValue).json")
        try LauncherPlan.writeProtectedCatalog(plan.catalogJSON, to: catalogURL)

        if dryRun {
            print(Self.agentLaunchPreview(plan))
            print("Catalog (0600): \(catalogURL.path)")
            return
        }

        try runSubprocess(plan)
    }

    static func agentLaunchPreview(_ plan: LauncherPlan) -> String {
        """
        Target: \(plan.target.rawValue)
        Command: \(plan.executable) (\(plan.arguments.count) arguments)
        Environment: \(plan.environment.keys.sorted().joined(separator: ", "))
        """
    }

    private func runSubprocess(_ plan: LauncherPlan) throws {
        let process = Process()
        process.executableURL = URL(fileURLWithPath: "/usr/bin/env")
        process.arguments = [plan.executable] + plan.arguments
        var merged = ProcessInfo.processInfo.environment
        for (key, value) in plan.environment { merged[key] = value }
        process.environment = merged
        try process.run()
        process.waitUntilExit()
        if process.terminationStatus != 0 {
            throw ExitCode(process.terminationStatus)
        }
    }
}

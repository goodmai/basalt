import Darwin
import Foundation

public enum CodingAgentTarget: String, Sendable, Equatable, Codable, CaseIterable {
    case claude
    case codex
    case codexApp = "codex_app"
    case opencode
    case copilot
    case vibe
    case openclaw
    case hermes
    case pi

    public var executableName: String {
        switch self {
        case .claude: "claude"
        case .codex: "codex"
        case .codexApp: "open"
        case .opencode: "opencode"
        case .copilot: "gh"
        case .vibe: "vibe"
        case .openclaw: "openclaw"
        case .hermes: "hermes"
        case .pi: "pi"
        }
    }

    public var usesAnthropicProtocol: Bool {
        switch self {
        case .claude: true
        case .codex, .codexApp, .opencode, .copilot, .vibe, .openclaw, .hermes, .pi: false
        }
    }
}

public struct LauncherEndpointConfig: Sendable, Equatable {
    public let host: String
    public let port: Int
    public let useTLS: Bool
    public let apiKey: String
    public let defaultModel: String
    public let catalogModels: [String]

    public init(
        host: String = "127.0.0.1",
        port: Int = 8080,
        useTLS: Bool = false,
        apiKey: String = "local",
        defaultModel: String = "basalt",
        catalogModels: [String] = []
    ) {
        self.host = host
        self.port = port
        self.useTLS = useTLS
        self.apiKey = apiKey.isEmpty ? "local" : apiKey
        self.defaultModel = defaultModel
        self.catalogModels = catalogModels
    }

    public var scheme: String { useTLS ? "https" : "http" }
    public var baseOrigin: String {
        let urlHost = host.contains(":") && !host.hasPrefix("[") ? "[\(host)]" : host
        return "\(scheme)://\(urlHost):\(port)"
    }

    public var openAIBaseURL: String { "\(baseOrigin)/v1" }
    public var healthURL: URL? { URL(string: "\(baseOrigin)/api/v1/health") }
}

public struct LauncherPlan: Sendable, Equatable {
    public let target: CodingAgentTarget
    public let executable: String
    public let arguments: [String]
    public let environment: [String: String]
    public let catalogJSON: Data

    public static func build(
        target: CodingAgentTarget,
        endpoint: LauncherEndpointConfig,
        extraArgs: [String] = []
    ) -> LauncherPlan {
        let model = endpoint.defaultModel
        var env: [String: String] = [
            "BASALT_BASE_URL": endpoint.baseOrigin,
            "BASALT_MODEL_CATALOG_COUNT": String(max(1, endpoint.catalogModels.count)),
        ]
        var args: [String] = []
        switch target {
        case .claude:
            env["ANTHROPIC_BASE_URL"] = endpoint.baseOrigin
            env["ANTHROPIC_AUTH_TOKEN"] = endpoint.apiKey
            env["ANTHROPIC_MODEL"] = model
            env["ANTHROPIC_DEFAULT_SONNET_MODEL"] = model
            env["ANTHROPIC_DEFAULT_HAIKU_MODEL"] = endpoint.catalogModels.first ?? model
            env["ANTHROPIC_DEFAULT_OPUS_MODEL"] = endpoint.catalogModels.last ?? model
        case .codex:
            env["OPENAI_BASE_URL"] = endpoint.openAIBaseURL
            env["OPENAI_API_KEY"] = endpoint.apiKey
            env["OPENAI_MODEL"] = model
            args = ["--model", model]
        case .codexApp:
            env["OPENAI_BASE_URL"] = endpoint.openAIBaseURL
            env["OPENAI_API_KEY"] = endpoint.apiKey
            args = ["-a", "Codex"]
        case .opencode:
            env["OPENAI_BASE_URL"] = endpoint.openAIBaseURL
            env["OPENAI_API_KEY"] = endpoint.apiKey
            env["OPENAI_MODEL"] = model
        case .copilot:
            env["OPENAI_BASE_URL"] = endpoint.openAIBaseURL
            env["OPENAI_API_KEY"] = endpoint.apiKey
            args = ["copilot"]
        case .vibe, .openclaw, .hermes, .pi:
            env["OPENAI_BASE_URL"] = endpoint.openAIBaseURL
            env["OPENAI_API_KEY"] = endpoint.apiKey
            env["OPENAI_MODEL"] = model
            env["BASALT_AGENT_TARGET"] = target.rawValue
        }
        args.append(contentsOf: extraArgs)
        let models = endpoint.catalogModels.isEmpty ? [model] : endpoint.catalogModels
        let payload: [String: Any] = [
            "agent": target.rawValue,
            "base_url": target.usesAnthropicProtocol ? endpoint.baseOrigin : endpoint.openAIBaseURL,
            "default_model": model,
            "models": models,
        ]
        let data = (try? JSONSerialization.data(withJSONObject: payload, options: [.prettyPrinted, .sortedKeys])) ?? Data()
        return LauncherPlan(target: target, executable: target.executableName, arguments: args, environment: env, catalogJSON: data)
    }

    public func childProcessEnvironment(
        inheriting base: [String: String] = BasaltEnvironment.processValues
    ) -> [String: String] {
        var merged = AgentEnvironmentSanitizer.scrubbedEnvironment(base)
        for (key, value) in environment {
            merged[key] = value
        }
        return merged
    }

    public static func pickModel(from candidates: [String], input: String?) -> String? {
        guard !candidates.isEmpty, let raw = input else { return nil }
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty, trimmed.lowercased() != "q" else { return nil }
        if let index = Int(trimmed), (1 ... candidates.count).contains(index) {
            return candidates[index - 1]
        }
        return candidates.first { $0 == trimmed }
    }

    public static func writeProtectedCatalog(_ data: Data, to url: URL) throws {
        let dir = url.deletingLastPathComponent()
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true, attributes: [.posixPermissions: 0o700])
        try ServerConfig.writeOwnerOnly(data, to: url)
    }
}

public enum ReadinessProbeResult: Sendable, Equatable {
    case ready(statusCode: Int, latencyMs: Double)
    case tcpRefused(reason: String)
    case httpUnhealthy(statusCode: Int)
    case invalidEndpoint(String)

    public var isReady: Bool {
        if case .ready = self { return true }
        return false
    }
}

public enum ServerReadinessProbe {
    public static func tcpAccepts(host: String, port: Int, timeoutMs: Int = 500) -> Bool {
        guard (1 ... 65_535).contains(port), timeoutMs > 0, let timeout = Int32(exactly: timeoutMs) else { return false }
        var hints = addrinfo()
        hints.ai_family = AF_UNSPEC
        hints.ai_socktype = SOCK_STREAM
        var result: UnsafeMutablePointer<addrinfo>?
        let bracketed = host.hasPrefix("[") && host.hasSuffix("]") && host.contains(":")
        let address = bracketed ? String(host.dropFirst().dropLast()) : host
        guard getaddrinfo(address, String(port), &hints, &result) == 0, let head = result else {
            return false
        }
        defer { freeaddrinfo(head) }
        var cursor: UnsafeMutablePointer<addrinfo>? = head
        while let info = cursor {
            if connectWithTimeout(info: info.pointee, timeoutMs: timeout) {
                return true
            }
            cursor = info.pointee.ai_next
        }
        return false
    }

    public static func probe(
        host: String,
        port: Int,
        useTLS: Bool = false,
        path: String = "/api/v1/health",
        timeoutSeconds: Double = 2.0,
        session: URLSession = .shared
    ) async -> ReadinessProbeResult {
        guard (1 ... 65_535).contains(port), !host.isEmpty, timeoutSeconds > 0,
              let halfTimeout = Int32(exactly: (timeoutSeconds * 500).rounded()) else {
            return .invalidEndpoint("\(host):\(port)")
        }
        let started = ContinuousClock.now
        let tcpTimeoutMs = max(50, Int(halfTimeout))
        guard tcpAccepts(host: host, port: port, timeoutMs: tcpTimeoutMs) else {
            return .tcpRefused(reason: "TCP connect refused or timed out on \(host):\(port)")
        }
        let origin = LauncherEndpointConfig(host: host, port: port, useTLS: useTLS).baseOrigin
        let normalizedPath = path.hasPrefix("/") ? path : "/\(path)"
        guard let url = URL(string: origin + normalizedPath) else {
            return .invalidEndpoint(origin + normalizedPath)
        }
        var request = URLRequest(url: url)
        request.timeoutInterval = max(0.2, timeoutSeconds)
        do {
            let (_, response) = try await session.data(for: request)
            let code = (response as? HTTPURLResponse)?.statusCode ?? 0
            let elapsed = ContinuousClock.now - started
            let latencyMs = Double(elapsed.components.seconds) * 1000.0 + Double(elapsed.components.attoseconds) / 1e15
            if (200 ... 299).contains(code) {
                return .ready(statusCode: code, latencyMs: latencyMs)
            }
            return .httpUnhealthy(statusCode: code)
        } catch {
            return .tcpRefused(reason: error.localizedDescription)
        }
    }

    private static func connectWithTimeout(info: addrinfo, timeoutMs: Int32) -> Bool {
        let fd = Darwin.socket(info.ai_family, info.ai_socktype, info.ai_protocol)
        guard fd >= 0 else { return false }
        defer { _ = Darwin.close(fd) }
        let flags = Darwin.fcntl(fd, F_GETFL, 0)
        guard flags >= 0, Darwin.fcntl(fd, F_SETFL, flags | O_NONBLOCK) == 0 else { return false }
        let rc = Darwin.connect(fd, info.ai_addr, info.ai_addrlen)
        if rc == 0 { return true }
        guard errno == EINPROGRESS else { return false }
        var pfd = pollfd(fd: fd, events: Int16(POLLOUT), revents: 0)
        guard Darwin.poll(&pfd, 1, timeoutMs) > 0 else { return false }
        var soError: Int32 = 0
        var len = socklen_t(MemoryLayout<Int32>.size)
        guard Darwin.getsockopt(fd, SOL_SOCKET, SO_ERROR, &soError, &len) == 0 else { return false }
        return soError == 0
    }
}

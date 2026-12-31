import Foundation
import ArgumentParser
import BasaltCore
import BasaltServer

struct ServeNetworkOptions: ParsableArguments {
    @Option(name: .shortAndLong, help: "REST API port (default: 8080; 0 picks a free port, reported by --announce-ready)")
    var port: Int?

    @Flag(name: .customLong("announce-ready"), help: ArgumentHelp(
        "Print one line, basalt-ready {\"port\":…,\"pid\":…,\"version\":…}, to stdout once the REST port is bound; for the Mac app's supervisor (not with --mcp, whose stdout is JSON-RPC)",
        visibility: .hidden))
    var announceReady = false

    @Option(name: .long, help: "Bind address (default: 127.0.0.1)")
    var host: String?

    @Option(
        name: .customLong("api-key"),
        help: "API key required for authenticating requests, mandatory when binding to a non-loopback address. Prefer the BASALT_API_KEY environment variable: argv is visible to every local user via ps."
    )
    var apiKey: String?

    @Flag(
        name: .customLong("auto-generate-key"),
        help: "Generate a new key for a non-loopback bind if missing. The startup message gives the path to its owner-only temporary file. Use BASALT_API_KEY for clients that reconnect."
    )
    var autoGenerateKey: Bool = false

    @Option(
        name: .customLong("rate-limit"),
        help: "Server-wide request limit per minute, 429 beyond it (default: off on loopback, \(ServerConfig.defaultRateLimitPerMinute) otherwise; 0 disables)"
    )
    var rateLimit: Int?

    @Option(
        name: .customLong("rate-burst"),
        help: "Maximum burst of requests allowed before 429 (default: min(rate-limit, 10); 0 disables burst capping)"
    )
    var rateBurst: Int?

    @Option(
        name: .customLong("allow-origin"),
        help: "Browser origin allowed to call the API besides loopback ones, e.g. https://app.example:3000 (repeatable; also allowed_origins in ~/.basalt/config.json)"
    )
    var allowOrigins: [String] = []

    @Option(
        name: .customLong("config"),
        help: "Path to a JSON server configuration file (default: ~/.basalt/config.json when it exists), or a basalt.yaml (.yaml/.yml) whose defaults.model, defaults.serve and defaults.mcp sections set serve options; flags on the command line win"
    )
    var configFile: String?

    @Flag(name: .customLong("no-default-config"), help: ArgumentHelp(visibility: .hidden))
    var noDefaultConfig = false

    @Option(name: .customLong("tls-port"), help: "Native TLS/HTTPS port (1...65535; requires --tls-cert and --tls-key)")
    var tlsPort: Int?

    @Option(name: .customLong("tls-cert"), help: "Path to PEM TLS server certificate file")
    var tlsCert: String?

    @Option(name: .customLong("tls-key"), help: "Path to PEM TLS private key file (0600 recommended)")
    var tlsKey: String?

    @Option(name: .customLong("tls-client-ca"), help: "Path to PEM client CA certificate for mTLS verification")
    var tlsClientCA: String?

    @Flag(name: .customLong("tls-require-client-cert"), help: "Require mTLS client certificates signed by --tls-client-ca")
    var tlsRequireClientCert = false

    @Flag(name: .customLong("strict-auth"), help: "Deny-by-default auth across all non-health routes including /swagger and /metrics")
    var strictAuth = false

    var configPath: String? {
        if let configFile { return configFile }
        return noDefaultConfig ? nil : ServeCommand.defaultConfigFileIfPresent()
    }

    func validateRates() throws {
        if let port { _ = try NetworkSettings.validPort(port, key: "--port") }
        _ = try NetworkSettings.nonNegativeRate(rateLimit, key: "--rate-limit", unit: " of requests per minute")
        _ = try NetworkSettings.nonNegativeRate(rateBurst, key: "--rate-burst")
        if let tlsConfig = try resolveTLSConfig() {
            try tlsConfig.validate()
        }
    }

    func resolveTLSConfig(environment: BasaltEnvironment = .live) throws -> TLSServerConfig? {
        let cert = tlsCert ?? environment.tlsCertPath
        let key = tlsKey ?? environment.tlsKeyPath
        let port = tlsPort ?? environment.tlsPort
        let clientCA = tlsClientCA ?? environment.tlsClientCAPath
        let requireClient = tlsRequireClientCert || environment.tlsRequireClientCert
        if cert == nil && key == nil && port == nil && clientCA == nil && !requireClient {
            return nil
        }
        guard let cert, !cert.isEmpty, let key, !key.isEmpty else {
            throw ValidationError("TLS requires both --tls-cert and --tls-key")
        }
        return TLSServerConfig(
            port: port ?? 8443,
            certPath: cert,
            keyPath: key,
            clientCAPath: clientCA,
            requireClientCert: requireClient
        )
    }
}

struct NetworkSettings: Sendable, Equatable {
    var port: Int
    var host: String
    var apiKey: String?
    var rateLimit: Int?
    var rateBurst: Int?
    var allowedOrigins: [String]
    var virtualKeys: [VirtualKey]
    private(set) var generatedKeyFile: URL?

    mutating func resolveKey(
        autoGenerate: Bool, directory: URL = FileManager.default.temporaryDirectory, report: (String) -> Void
    ) throws {
        let access = try ServerConfig.resolveApiKey(host: host, apiKey: apiKey, autoGenerateKeyIfMissing: autoGenerate)
        if access.generated, let generated = access.key {
            let file = directory.appendingPathComponent("basalt-serve-\(UUID().uuidString).key")
            try ServerConfig.writeOwnerOnly(Data(generated.utf8), to: file)
            generatedKeyFile = file
            report("Generated API key saved to \(file.path) (0600). Removed on normal shutdown.")
        }
        apiKey = access.key
    }

    func removeGeneratedKey() {
        if let generatedKeyFile { unlink(generatedKeyFile.path) }
    }

    struct Flags: Sendable, Equatable {
        var port: Int?
        var host: String?
        var apiKey: String?
        var rateLimit: Int?
        var rateBurst: Int?
        var allowedOrigins: [String] = []
    }

    static func resolve(_ flags: Flags, file: ConfigSection) throws -> NetworkSettings {
        let port = try validPort(flags.port ?? file.value("port", as: Int.self) ?? 8080, key: flags.port != nil ? "--port" : "port")
        let rateLimit = try nonNegativeRate(
            flags.rateLimit ?? file.value("rate_limit", as: Int.self), key: "rate_limit", unit: " of requests per minute")
        let rateBurst = try nonNegativeRate(flags.rateBurst ?? file.value("rate_burst", as: Int.self), key: "rate_burst")
        let allowedOrigins = try Self.allowedOrigins(flags.allowedOrigins, in: file)
        let virtualKeys = try Self.virtualKeys(in: file)
        return NetworkSettings(
            port: port,
            host: try validHost(flags.host ?? file.value("host", as: String.self) ?? "127.0.0.1"),
            apiKey: try nonBlank(flags.apiKey) ?? file.value("api_key", as: String.self),
            rateLimit: rateLimit,
            rateBurst: rateBurst,
            allowedOrigins: allowedOrigins,
            virtualKeys: virtualKeys
        )
    }

    static func validHost(_ host: String) throws -> String {
        let value = host.trimmingCharacters(in: .whitespacesAndNewlines)
        let forbidden = CharacterSet(charactersIn: "/@?#=\\").union(.whitespacesAndNewlines).union(.controlCharacters)
        guard !value.isEmpty, (value.removingPercentEncoding ?? value).rangeOfCharacter(from: forbidden) == nil else {
            throw ValidationError("Expected a hostname or IP address without credentials, paths or query parameters.")
        }
        return value
    }

    static func validPort(_ port: Int, key: String) throws -> Int {
        guard (0 ... 65_535).contains(port) else {
            throw ValidationError("\(key) must be in 0...65535, got \(port)")
        }
        return port
    }

    static func nonBlank(_ key: String?) -> String? {
        key.flatMap { $0.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty ? nil : $0 }
    }

    static func nonNegativeRate(_ value: Int?, key: String, unit: String = "") throws -> Int? {
        if let value, value < 0 {
            throw ValidationError("\(key) must be 0 (off) or a positive number\(unit), got \(value)")
        }
        return value
    }

    static func allowedOrigins(_ cli: [String], in file: ConfigSection) throws -> [String] {
        let origins = try cli + (file.value("allowed_origins", as: [String].self) ?? [])
        for origin in origins where RequestGuardMiddleware.parseOrigin(origin) == nil {
            throw ValidationError("Expected an HTTP or HTTPS origin with a host and optional port, without credentials, paths or wildcards.")
        }
        return origins
    }

    static func virtualKeys(in file: ConfigSection) throws -> [VirtualKey] {
        let keys = try (file.value("virtual_keys", as: [[String: Any]].self) ?? []).map(virtualKey)
        if Set(keys.map(\.id)).count != keys.count || Set(keys.map(\.key)).count != keys.count {
            throw ValidationError("virtual_keys: ids and keys must be unique")
        }
        return keys
    }

    static func virtualKey(_ entry: [String: Any]) throws -> VirtualKey {
        guard let key = entry["key"] as? String, key.count >= 16, let id = entry["id"] as? String, !id.isEmpty else {
            throw ValidationError("virtual_keys: every entry needs \"id\" and a \"key\" of at least 16 characters")
        }
        let budget = entry["max_budget"].flatMap { $0 is NSNull ? nil : $0 }
        if let budget, (budget as? NSNumber).map({ CFGetTypeID($0) == CFBooleanGetTypeID() || !$0.doubleValue.isFinite || $0.doubleValue < 0 }) ?? true {
            throw ValidationError("virtual_keys.max_budget must be a non-negative number of USD")
        }
        return VirtualKey(key: key, id: id, maxBudget: (budget as? NSNumber)?.doubleValue)
    }
}

struct ConfigSection {
    var values: [String: Any] = [:]
    var keyPrefix = ""

    static func fileURL(_ path: String) -> URL {
        URL(fileURLWithPath: (path as NSString).expandingTildeInPath)
    }

    static func serverConfig(at path: String?) throws -> ConfigSection {
        guard let path else { return ConfigSection() }
        let url = fileURL(path)
        do {
            return ConfigSection(values: try ServerConfig.load(from: url))
        } catch {
            throw ValidationError("Cannot read server config \(url.path): \(error.localizedDescription)")
        }
    }

    static func cloudFallback(at path: String?) throws -> ConfigSection {
        var section = ConfigSection(keyPrefix: "cloud_fallback.")
        guard let path, let raw = try ServerConfig.load(from: fileURL(path))["cloud_fallback"] else { return section }
        guard let values = raw as? [String: Any] else {
            throw ValidationError("--config: \"cloud_fallback\" must be an object")
        }
        section.values = values
        return section
    }

    func value<T>(_ key: String, as _: T.Type) throws -> T? {
        guard let raw = values[key], !(raw is NSNull) else { return nil }
        guard CFGetTypeID(raw as CFTypeRef) != CFBooleanGetTypeID() || T.self == Bool.self, let typed = raw as? T else {
            throw ValidationError("--config: \"\(keyPrefix)\(key)\" must be \(T.self), got \(type(of: raw))")
        }
        return typed
    }
}

extension ServeCommand {
    var port: Int? { network.port }
    var host: String? { network.host }
    var apiKey: String? { network.apiKey }
    var allowOrigins: [String] { network.allowOrigins }

    static func defaultConfigFileIfPresent() -> String? {
        let url = ServerConfig.defaultConfigFileURL
        return FileManager.default.fileExists(atPath: url.path) ? url.path : nil
    }

    func resolveAccess() throws -> NetworkSettings {
        var settings = try Self.resolveNetwork(
            NetworkSettings.Flags(
                port: network.port, host: network.host,
                apiKey: network.apiKey ?? BasaltEnvironment.live.apiKey,
                rateLimit: network.rateLimit, rateBurst: network.rateBurst, allowedOrigins: network.allowOrigins),
            configFile: network.configPath
        )
        do {
            try settings.resolveKey(autoGenerate: network.autoGenerateKey, report: log)
        } catch ServerConfigError.missingApiKeyForNonLoopback(let badHost) {
            log("\(red("Security error:")) Refusing to start on non-loopback interface '\(badHost)' without an API key.")
            log("Pass \(bold("--api-key <secret>")) or \(bold("--auto-generate-key")) to enable access.")
            throw ValidationError("Refusing to start on non-loopback interface '\(badHost)' without an API key. Pass --api-key <secret> or --auto-generate-key to protect external access.")
        }
        return settings
    }
}

import BasaltCore
import Foundation

public struct LifecycleMCPToolResult: Sendable, Equatable {
    public let payload: [String: String]
    public let isError: Bool

    public init(payload: [String: String], isError: Bool = false) {
        self.payload = payload
        self.isError = isError
    }
}

public actor LifecycleMCPServer {
    public static let supportedProtocolVersions = [
        "2025-06-18",
        "2025-03-26",
        "2024-11-05",
    ]

    public static let toolNames: [String] = [
        "basalt_manage_status",
        "basalt_manage_models",
        "basalt_manage_scan",
        "basalt_manage_remove",
        "basalt_manage_reset_model",
        "basalt_manage_install",
        "basalt_manage_start",
        "basalt_manage_stop",
        "basalt_manage_logs",
        "basalt_manage_benchmark",
        "basalt_manage_connect_info",
    ]

    let stateDirectory: URL
    let logFileURL: URL
    let configPath: String
    let allowedRoots: [URL]

    public static func defaultAllowedRoots(stateDirectory: URL) -> [URL] {
        let home = FileManager.default.homeDirectoryForCurrentUser
        return [
            ModelCache.root,
            home.appendingPathComponent(".basalt"),
            stateDirectory,
        ]
    }

    public init(
        stateDirectory: URL = FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent(".basalt-mcp"),
        logFileURL: URL = FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent(".basalt/logs/serve.log"),
        configPath: String = ServerConfig.defaultConfigFileURL.path,
        allowedRoots: [URL]? = nil
    ) {
        self.stateDirectory = stateDirectory
        self.logFileURL = logFileURL
        self.configPath = configPath
        self.allowedRoots = allowedRoots ?? Self.defaultAllowedRoots(stateDirectory: stateDirectory)
    }

    public static func negotiateProtocolVersion(_ requested: String?) -> String {
        guard let requested, supportedProtocolVersions.contains(requested) else {
            return supportedProtocolVersions[0]
        }
        return requested
    }

    public func handleLine(_ line: String) async -> String? {
        guard let data = line.data(using: .utf8),
              let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            return encodeJSON([
                "jsonrpc": "2.0",
                "error": ["code": -32700, "message": "Parse error"],
            ])
        }
        let idValue = obj["id"]
        guard let method = obj["method"] as? String else { return nil }
        let params = obj["params"] as? [String: Any] ?? [:]
        switch method {
        case "initialize":
            let requested = params["protocolVersion"] as? String
            let result: [String: Any] = [
                "protocolVersion": Self.negotiateProtocolVersion(requested),
                "capabilities": ["tools": ["listChanged": false]],
                "serverInfo": ["name": "basalt-manage", "version": HealthResponse.version],
            ]
            return encodeResponse(id: idValue, result: result)
        case "ping":
            return encodeResponse(id: idValue, result: [String: Any]())
        case "tools/list":
            let tools = Self.toolNames.map { ["name": $0, "description": $0, "inputSchema": ["type": "object"]] as [String: Any] }
            return encodeResponse(id: idValue, result: ["tools": tools])
        case "tools/call":
            let name = params["name"] as? String ?? ""
            let args = params["arguments"] as? [String: Any] ?? [:]
            let outcome = await invokeTool(name: name, arguments: args)
            let jsonText = encodeJSON(outcome.payload) ?? "{}"
            let body: [String: Any] = [
                "content": [["type": "text", "text": jsonText]],
                "structuredContent": outcome.payload,
                "isError": outcome.isError,
            ]
            return encodeResponse(id: idValue, result: body)
        default:
            return encodeJSON([
                "jsonrpc": "2.0",
                "id": idValue ?? NSNull(),
                "error": ["code": -32601, "message": "Method not found: \(method)"],
            ])
        }
    }

    private func encodeResponse(id: Any?, result: Any) -> String? {
        encodeJSON(["jsonrpc": "2.0", "id": id ?? NSNull(), "result": result])
    }

    private func encodeJSON(_ object: Any) -> String? {
        guard JSONSerialization.isValidJSONObject(object),
              let data = try? JSONSerialization.data(withJSONObject: object, options: [.sortedKeys]) else {
            return nil
        }
        return String(decoding: data, as: UTF8.self)
    }
}

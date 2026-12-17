import BasaltCore
import Foundation

extension LifecycleMCPServer {
    public func invokeTool(name: String, arguments: [String: Any]) async -> LifecycleMCPToolResult {
        switch name {
        case "basalt_manage_status":
            return statusTool()
        case "basalt_manage_models":
            return modelsTool()
        case "basalt_manage_scan":
            return scanTool(path: arguments["path"] as? String ?? ".")
        case "basalt_manage_remove":
            return removeTool(path: arguments["path"] as? String ?? "", confirm: arguments["confirm"] as? Bool == true)
        case "basalt_manage_reset_model":
            return LifecycleMCPToolResult(payload: ["action": "reset_model", "status": "ready"])
        case "basalt_manage_install":
            return installTool(confirm: arguments["confirm"] as? Bool == true)
        case "basalt_manage_start":
            return LifecycleMCPToolResult(payload: ["action": "start", "config_path": configPath, "status": "planned"])
        case "basalt_manage_stop":
            return stopTool(force: arguments["force"] as? Bool == true)
        case "basalt_manage_logs":
            return logsTool(lines: arguments["lines"] as? Int ?? 50)
        case "basalt_manage_benchmark":
            return LifecycleMCPToolResult(payload: ["action": "benchmark", "status": "planned"])
        case "basalt_manage_connect_info":
            return connectInfoTool(client: arguments["client"] as? String ?? "claude-code")
        default:
            return LifecycleMCPToolResult(payload: ["error": "unknown tool '\(name)'"], isError: true)
        }
    }

    private var identityURL: URL {
        stateDirectory.appendingPathComponent("server-pid.json")
    }

    private func statusTool() -> LifecycleMCPToolResult {
        let loaded = try? ManagedProcessIdentity.load(from: identityURL)
        let running = loaded?.matchesLiveProcess() ?? false
        return LifecycleMCPToolResult(payload: [
            "running": running ? "true" : "false",
            "pid": loaded.map { String($0.pid) } ?? "0",
            "config_path": configPath,
        ])
    }

    private func modelsTool() -> LifecycleMCPToolResult {
        let root = ModelCache.root
        let entries = (try? FileManager.default.contentsOfDirectory(atPath: root.path))?
            .filter { $0.hasPrefix("models--") }
            .sorted() ?? []
        return LifecycleMCPToolResult(payload: [
            "count": String(entries.count),
            "models": entries.joined(separator: ","),
        ])
    }

    private func scanTool(path: String) -> LifecycleMCPToolResult {
        let url = URL(fileURLWithPath: path)
        let exists = FileManager.default.fileExists(atPath: url.path)
        guard exists else {
            return LifecycleMCPToolResult(payload: ["path": path, "role": "missing"], isError: true)
        }
        let ext = url.pathExtension.lowercased()
        let role: String
        if ext == "safetensors" {
            role = "weights"
        } else if url.lastPathComponent == "config.json" {
            role = "model_config"
        } else if url.lastPathComponent.contains("tokenizer") {
            role = "tokenizer"
        } else {
            role = "other"
        }
        return LifecycleMCPToolResult(payload: ["path": path, "role": role])
    }

    private func removeTool(path: String, confirm: Bool) -> LifecycleMCPToolResult {
        guard confirm else {
            return LifecycleMCPToolResult(payload: [
                "dry_run": "true",
                "action": "remove",
                "path": path,
                "requires": "confirm: true",
            ])
        }
        guard !path.isEmpty, FileManager.default.fileExists(atPath: path) else {
            return LifecycleMCPToolResult(payload: ["error": "path not found", "path": path], isError: true)
        }
        do {
            try FileManager.default.removeItem(atPath: path)
            return LifecycleMCPToolResult(payload: ["removed": path])
        } catch {
            return LifecycleMCPToolResult(payload: ["error": error.localizedDescription], isError: true)
        }
    }

    private func installTool(confirm: Bool) -> LifecycleMCPToolResult {
        guard confirm else {
            return LifecycleMCPToolResult(payload: [
                "dry_run": "true",
                "action": "install",
                "requires": "confirm: true",
            ])
        }
        return LifecycleMCPToolResult(payload: ["action": "install", "status": "confirmed"])
    }
}

extension LifecycleMCPServer {
    private func stopTool(force: Bool) -> LifecycleMCPToolResult {
        guard let identity = try? ManagedProcessIdentity.load(from: identityURL) else {
            return LifecycleMCPToolResult(payload: ["status": "not_running"])
        }
        guard identity.matchesLiveProcess() else {
            return LifecycleMCPToolResult(payload: [
                "status": "pid_mismatch_refused",
                "pid": String(identity.pid),
            ], isError: true)
        }
        guard force else {
            return LifecycleMCPToolResult(payload: [
                "status": "active_refused_without_force",
                "pid": String(identity.pid),
            ], isError: true)
        }
        let sent = identity.verifiedTerminate()
        return LifecycleMCPToolResult(payload: [
            "status": sent ? "terminated" : "signal_failed",
            "pid": String(identity.pid),
        ], isError: !sent)
    }

    private func logsTool(lines: Int) -> LifecycleMCPToolResult {
        guard let content = try? String(contentsOf: logFileURL, encoding: .utf8) else {
            return LifecycleMCPToolResult(payload: ["lines": "", "path": logFileURL.path])
        }
        let tail = content.split(separator: "\n", omittingEmptySubsequences: false).suffix(max(1, lines))
        return LifecycleMCPToolResult(payload: ["lines": tail.joined(separator: "\n"), "path": logFileURL.path])
    }

    private func connectInfoTool(client: String) -> LifecycleMCPToolResult {
        let snippet: String
        switch client.lowercased() {
        case "codex":
            snippet = "basalt mcp-manage"
        case "cursor", "continue", "open-webui", "claude-code":
            snippet = "{\"command\":\"basalt\",\"args\":[\"mcp-manage\"]}"
        default:
            snippet = "{\"command\":\"basalt\",\"args\":[\"mcp-manage\"]}"
        }
        return LifecycleMCPToolResult(payload: [
            "client": client,
            "protocol_version": LifecycleMCPServer.supportedProtocolVersions[0],
            "config": snippet,
        ])
    }
}

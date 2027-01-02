import BasaltCore
import Darwin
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
        guard let containedPath = resolveContainedTarget(path, allowRootSelf: true) else {
            return LifecycleMCPToolResult(payload: ["error": "path outside allowed roots", "path": path], isError: true)
        }
        let url = URL(fileURLWithPath: containedPath)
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
        guard let containedPath = resolveContainedTarget(path, allowRootSelf: false) else {
            return LifecycleMCPToolResult(payload: ["error": "path outside allowed roots", "path": path], isError: true)
        }
        guard FileManager.default.fileExists(atPath: containedPath) else {
            return LifecycleMCPToolResult(payload: ["error": "path not found", "path": path], isError: true)
        }
        do {
            try FileManager.default.removeItem(atPath: containedPath)
            return LifecycleMCPToolResult(payload: ["removed": containedPath])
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

    private enum BoundedLogRead {
        case content(Data)
        case oversized
        case unavailable
    }

    private static let maxLogReadBytes = 1 * 1024 * 1024

    private func logsTool(lines: Int) -> LifecycleMCPToolResult {
        let clampedLines = min(max(1, lines), 2_000)
        switch Self.readBoundedRegularLog(at: logFileURL, maxBytes: Self.maxLogReadBytes) {
        case .unavailable:
            return LifecycleMCPToolResult(payload: ["lines": "", "path": logFileURL.path])
        case .oversized:
            return LifecycleMCPToolResult(
                payload: [
                    "error": "log file exceeds \(Self.maxLogReadBytes) byte redaction limit",
                    "lines": "",
                    "path": logFileURL.path,
                ],
                isError: true
            )
        case .content(let data):
            let redacted = SecretRedactor.redact(String(decoding: data, as: UTF8.self))
            let tail = Self.tailLines(redacted, limit: clampedLines)
            return LifecycleMCPToolResult(payload: ["lines": tail, "path": logFileURL.path])
        }
    }

    private static func tailLines(_ text: String, limit: Int) -> String {
        guard !text.isEmpty else { return "" }
        var parts = text.split(omittingEmptySubsequences: false, whereSeparator: \.isNewline)
        if parts.last == "" {
            parts.removeLast()
        }
        return parts.suffix(limit).joined(separator: "\n")
    }

    private func resolveContainedTarget(_ rawPath: String, allowRootSelf: Bool) -> String? {
        guard !allowedRoots.isEmpty else { return nil }
        let trimmed = rawPath.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty, !trimmed.contains("\0"), !trimmed.contains("\\") else { return nil }
        guard !trimmed.split(separator: "/", omittingEmptySubsequences: false).contains("..") else { return nil }
        let expanded = (trimmed as NSString).expandingTildeInPath
        guard !expanded.isEmpty, !expanded.contains("\0") else { return nil }
        let standardized = URL(fileURLWithPath: expanded).standardizedFileURL.path
        var st = stat()
        if Darwin.lstat(standardized, &st) == 0, (st.st_mode & S_IFMT) == S_IFLNK {
            return nil
        }
        let resolved = URL(fileURLWithPath: standardized).resolvingSymlinksInPath().standardizedFileURL.path
        let canonicalRoots = allowedRoots.map { $0.resolvingSymlinksInPath().standardizedFileURL.path }
        guard VerifyPathPolicy.isContained(resolved, under: canonicalRoots) else { return nil }
        if !allowRootSelf, canonicalRoots.contains(resolved) { return nil }
        return resolved
    }

    private static func readBoundedRegularLog(at url: URL, maxBytes: Int) -> BoundedLogRead {
        let fd = Darwin.open(url.path, O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC)
        guard fd >= 0 else { return .unavailable }
        defer { Darwin.close(fd) }
        var st = stat()
        guard Darwin.fstat(fd, &st) == 0, (st.st_mode & S_IFMT) == S_IFREG else { return .unavailable }
        guard st.st_size >= 0, st.st_size <= Int64(maxBytes) else { return .oversized }
        var out = Data()
        out.reserveCapacity(Int(st.st_size))
        var buf = [UInt8](repeating: 0, count: 16_384)
        while true {
            let want = min(buf.count, (maxBytes + 1) - out.count)
            let n = Darwin.read(fd, &buf, want)
            if n > 0 {
                out.append(contentsOf: buf[0 ..< n])
                if out.count > maxBytes {
                    return .oversized
                }
            } else if n == 0 {
                break
            } else if errno == EINTR {
                continue
            } else {
                return .unavailable
            }
        }
        var endStat = stat()
        guard Darwin.fstat(fd, &endStat) == 0,
              (endStat.st_mode & S_IFMT) == S_IFREG,
              endStat.st_size <= Int64(maxBytes),
              out.count <= maxBytes else {
            return .oversized
        }
        return .content(out)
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

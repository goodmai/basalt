import ArgumentParser
import BasaltCore
import BasaltServer
import Foundation

struct MCPManageCommand: AsyncParsableCommand {
    static let configuration = CommandConfiguration(
        commandName: "mcp-manage",
        abstract: "Standalone zero-dependency lifecycle management MCP server (MCP 2025-06-18 over stdio)"
    )

    @Option(name: .customLong("state-dir"), help: "Directory for PID/start-time identity records")
    var stateDir: String?

    func run() async throws {
        let stateURL = stateDir.map { URL(fileURLWithPath: $0) }
            ?? FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent(".basalt-mcp")
        let server = LifecycleMCPServer(stateDirectory: stateURL)
        for try await line in FileHandle.standardInput.bytes.lines {
            guard !line.isEmpty else { continue }
            if let reply = await server.handleLine(line) {
                print(reply)
                fflush(stdout)
            }
        }
    }
}

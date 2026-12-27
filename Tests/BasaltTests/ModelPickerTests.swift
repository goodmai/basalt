import ArgumentParser
@testable import BasaltCLI
import Foundation
import Testing

@Suite("Local chat and serve model selection (#1775)")
struct ModelPickerTests {
    private func snapshot(in root: URL, name: String = "tiny") throws -> URL {
        let path = root.appendingPathComponent("models--org--\(name)/snapshots/main")
        try FileManager.default.createDirectory(at: path, withIntermediateDirectories: true)
        try Data(#"{"quantization":{"bits":4}}"#.utf8).write(to: path.appendingPathComponent("config.json"))
        return path
    }

    @Test("Cancellation, invalid input and EOF never fall back to another model", arguments: ["q", " Q ", "0", "junk", "999", nil] as [String?])
    func cancelled(_ input: String?) async throws {
        let chat = try ChatCommand.parse([])
        await #expect(throws: ValidationError.self) {
            _ = try await chat.resolveModelPath(read: { input })
        }
    }

    @Test("Chat filters resolve only the chosen local snapshot")
    func localOnly() async throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: root) }
        let local = try snapshot(in: root)
        let chat = try ChatCommand.parse(["--bits", "4", "--author", "org", "--first"])
        let path = try await chat.resolveModelPath(in: root) {
            Issue.record("First match should not prompt")
            return nil
        }
        #expect(path == local.path)
        let noMatch = try ChatCommand.parse(["-q", "8bit", "--first"])
        await #expect(throws: ExitCode.self) {
            _ = try await noMatch.resolveModelPath(in: root, read: { "1" })
        }
        try FileManager.default.removeItem(at: local)
        #expect(throws: ValidationError.self) { try ModelFilterPicker.cachedPath(for: "org/tiny", in: root) }
    }

    @Test("Explicit pick overrides a repo but explicit paths keep priority")
    func explicitPick() async throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: root) }
        let local = try snapshot(in: root)
        let chat = try ChatCommand.parse(["--model", "org/unused", "--pick", "--name", "tiny"])
        let path = try await chat.resolveModelPath(in: root, read: { " 1 " })
        #expect(path == local.path)
        await #expect(throws: ExitCode.self) {
            _ = try await chat.resolveModelPath(in: root, read: { nil })
        }
        let explicit = try ChatCommand.parse(["--model-path", local.path, "--pick", "--bits", "8"])
        let chosen = try await explicit.resolveModelPath(in: root, read: { nil })
        #expect(chosen == local.path)

        let serve = try ServeCommand.parse(["org/unused", "--pick", "--bits", "4"])
        let id = try await serve.modelFilter.cachedSelection(
            model: serve.target, path: serve.modelPath, in: root, read: { "1" }, log: { _ in }
        )
        #expect(id == "org/tiny")
        let subfolder = try ServeCommand.parse(["--model", "org/requested", "--quant", "4bit"])
        let skipped = try await subfolder.modelFilter.cachedSelection(
            model: subfolder.model, path: nil, in: root, read: { "1" }, log: { _ in }
        )
        #expect(skipped == nil && subfolder.quant == "4bit")
    }

    @Test("MCP reserves stdin while allowing unambiguous or automatic local selection")
    func mcpReservesInput() async throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: root) }
        _ = try snapshot(in: root)
        let explicit = try ServeCommand.parse(["--mcp", "--model", "org/unused", "--pick", "--bits", "4"])
        let read: () -> String? = {
            Issue.record("MCP owns the JSON-RPC input stream")
            return "1"
        }
        await #expect(throws: ValidationError.self) {
            _ = try await explicit.cachedSelection(in: root, read: read)
        }
        let single = try ServeCommand.parse(["--mcp", "--bits", "4"])
        let id = try await single.cachedSelection(in: root, read: read)
        #expect(id == "org/tiny")
        _ = try snapshot(in: root, name: "other")
        await #expect(throws: ValidationError.self) {
            _ = try await single.cachedSelection(in: root, read: read)
        }
        let first = try ServeCommand.parse(["--mcp", "--bits", "4", "--sort", "name", "--asc", "--first"])
        let chosen = try await first.cachedSelection(in: root, read: read)
        #expect(chosen == "org/other")
    }

    @Test("An empty download selection fails instead of reporting success", arguments: ["--yes", "--first", "--pick"])
    func noDownloadMatches(_ option: String) throws {
        let command = try DownloadSubcommand.parse([option, "--name", "missing"])
        #expect(throws: ValidationError.self) { try command.selectDownload(from: []) }
    }

    @Test("Remote IDs are explicit unless a picker was requested")
    func explicitRemotePick() throws {
        let download = try DownloadSubcommand.parse(["org/old", "--pick", "--name", "tiny"])
        let pull = try PullSubcommand.parse(["org/old", "--pick", "--quant", "4bit"])
        #expect(download.filter.explicitID(download.modelId) == nil)
        #expect(pull.filter.explicitID(pull.repo) == nil)
        let direct = try PullSubcommand.parse(["org/direct", "--name", "tiny"])
        #expect(direct.filter.explicitID(direct.repo) == "org/direct")
        let auto = try DownloadSubcommand.parse(["--bits", "4", "--yes"])
        #expect(auto.filter.first)
        #expect(throws: Error.self) { try DownloadSubcommand.parse(["--yes", "--pick"]) }
        #expect(throws: Error.self) { try ChatCommand.parse(["--pick", "--first"]) }
        #expect(throws: Error.self) { try ChatCommand.parse(["--bits", "bad"]) }
    }
}

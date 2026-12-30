import Foundation
import Testing
@testable import BasaltCLI
import BasaltCore

@Suite("Server credential handoff (#1858)")
struct ServeAccessDiagnosticsTests {
    @Test("The agent preview omits both environment values and opaque forwarded arguments")
    func launcherPreview() {
        let marker = UUID().uuidString
        let endpoint = LauncherEndpointConfig(apiKey: marker, defaultModel: marker)
        let arguments = ["--session", "private-session-fixture"]
        for target in CodingAgentTarget.allCases {
            let plan = LauncherPlan.build(target: target, endpoint: endpoint, extraArgs: arguments)
            let summary = LaunchCommand.agentLaunchPreview(plan)
            #expect(summary.contains(target.rawValue))
            #expect(summary.contains(target.usesAnthropicProtocol ? "ANTHROPIC_AUTH_TOKEN" : "OPENAI_API_KEY"))
            #expect(!summary.contains(marker))
            #expect(!summary.contains("private-session-fixture"))
            #expect(plan.arguments.suffix(2).elementsEqual(arguments))
        }
    }

    @Test("The startup diagnostic identifies an owner-only file and omits the generated value")
    func generatedKey() throws {
        var settings = try ServeCommand.resolveNetwork(.init(host: "0.0.0.0"), configFile: nil)
        var lines: [String] = []
        try settings.resolveKey(autoGenerate: true) { lines.append($0) }
        defer { settings.removeGeneratedKey() }
        let url = try #require(settings.generatedKeyFile)
        let key = try #require(settings.apiKey)
        let attributes = try FileManager.default.attributesOfItem(atPath: url.path)
        #expect(attributes[.posixPermissions] as? Int == 0o600)
        let matches = try Data(contentsOf: url) == Data(key.utf8)
        #expect(matches)
        #expect(lines.count == 1)
        #expect(lines.first?.contains(url.path) == true)
        let disclosed = lines.contains { $0.contains(key) }
        #expect(!disclosed)
        settings.removeGeneratedKey()
        #expect(!FileManager.default.fileExists(atPath: url.path))
    }

    @Test("Loopback and configured keys require no handoff")
    func noGeneratedKey() throws {
        for flags in [
            NetworkSettings.Flags(host: "127.0.0.1"),
            NetworkSettings.Flags(host: "0.0.0.0", apiKey: "fixture")
        ] {
            var settings = try ServeCommand.resolveNetwork(flags, configFile: nil)
            try settings.resolveKey(autoGenerate: true) { _ in Issue.record("Unexpected diagnostic") }
            #expect(settings.apiKey == flags.apiKey)
            #expect(settings.generatedKeyFile == nil)
        }
    }

    @Test("Failed delivery stops startup without falling back to logging")
    func failedWrite() throws {
        var settings = try ServeCommand.resolveNetwork(.init(host: "0.0.0.0"), configFile: nil)
        let absent = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        #expect(throws: (any Error).self) {
            try settings.resolveKey(autoGenerate: true, directory: absent) { _ in Issue.record("Unexpected diagnostic") }
        }
        #expect(settings.generatedKeyFile == nil)
        #expect(settings.apiKey == nil)
    }

    @Test("Budget validation does not echo the virtual key record")
    func invalidBudget() throws {
        let marker = UUID().uuidString
        let record = ["id": marker, "key": marker, "max_budget": marker]
        do {
            _ = try NetworkSettings.virtualKey(record)
            Issue.record("Accepted a malformed budget")
        } catch {
            let reason = String(describing: error)
            #expect(reason.contains("max_budget"))
            #expect(!reason.contains(marker))
        }
    }

    @Test("Config type errors omit the rejected authentication data", arguments: ["api_key", "virtual_keys"])
    func invalidValue(_ field: String) throws {
        let marker = UUID().uuidString
        let file = ConfigSection(values: [field: ["session": marker]])
        do {
            _ = try NetworkSettings.resolve(.init(), file: file)
            Issue.record("Accepted a malformed credential field")
        } catch {
            let reason = String(describing: error)
            #expect(reason.contains(field))
            #expect(!reason.contains(marker))
        }
    }
}

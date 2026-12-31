import Foundation
import Testing
@testable import BasaltCLI
import BasaltCore

@Suite("Server credential handoff (#1858)")
struct ServeAccessDiagnosticsTests {
    @Test("Host validation preserves local, wildcard and IPv6 addresses", arguments: [
        "localhost", "0.0.0.0", "127.0.0.1", "::", "::1", "[::1]", "fe80::1%en0", "basalt.local"
    ])
    func acceptedHost(_ host: String) throws {
        #expect(try NetworkSettings.validHost(" \(host) ") == host)
    }

    @Test("Host and origin diagnostics never echo URL credentials")
    func credentialInEndpoint() throws {
        let marker = UUID().uuidString
        let launch = try LaunchCommand.parse(["claude"])
        for value in ["https://user:\(marker)@example.org", "user:\(marker)@localhost", "localhost?key=\(marker)", "localhost%3Fkey%3D\(marker)"] {
            let file = ConfigSection(values: ["host": value])
            let explicit = try LaunchCommand.parse(["claude", "--host", value])
            let env = BasaltEnvironment(["BASALT_LAUNCH_HOST": value])
            #expect(throws: (any Error).self) { try explicit.serverHost(in: BasaltEnvironment([:])) }
            #expect(throws: (any Error).self) { try launch.serverHost(in: env) }
            do {
                _ = try NetworkSettings.resolve(.init(), file: file)
                Issue.record("Accepted a malformed host")
            } catch {
                #expect(!String(describing: error).contains(marker))
            }
        }
        do {
            _ = try NetworkSettings.allowedOrigins(["https://user:\(marker)@example.org"], in: ConfigSection(values: [:]))
            Issue.record("Accepted an origin with credentials")
        } catch {
            #expect(!String(describing: error).contains(marker))
        }
    }

    @Test("The launcher consumes its credential and preview flags on either side of the target", arguments: [false, true])
    func launchOptionOrder(targetFirst: Bool) throws {
        let marker = UUID().uuidString
        let flags = ["--dry-run", "--skip-probe", "--api-key", marker]
        let target = ["claude"]
        let tail = ["--agent-flag", "example"]
        let options = targetFirst ? target + flags : flags + target
        let command = try LaunchCommand.parse(options + tail)
        #expect(command.dryRun)
        #expect(command.skipProbe)
        #expect(command.apiKey == marker)
        #expect(command.agentArguments == tail)
    }

    @Test("An explicit separator protects colliding agent options")
    func launchOptionSeparator() throws {
        let child = ["--model", "agent-model", "-p", "prompt", "--", "more"]
        let command = try LaunchCommand.parse(["codex", "--model", "basalt-model", "--"] + child)
        #expect(command.model == "basalt-model")
        #expect(command.agentArguments == child)
    }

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

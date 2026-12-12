import Foundation
import ArgumentParser
import BasaltCore
import BasaltBench

extension FrontierMathLabFilter: ExpressibleByArgument {}

enum FrontierMathWatchFormat: String, Sendable, CaseIterable, ExpressibleByArgument {
    case markdown
    case json
}

extension BenchCommand {
    struct MathWatch: AsyncParsableCommand {
        static let configuration = CommandConfiguration(
            commandName: "math-watch",
            abstract: "Track OpenAI, Anthropic, and Google DeepMind frontier math repos and diff updates against #1310 hypotheses"
        )

        @Option(name: .customLong("lab"), help: "Filter tracked repositories by lab: all | openai | anthropic | deepmind")
        var lab: FrontierMathLabFilter = .all

        @Option(name: .customLong("state"), help: "Path to persisted watch snapshot JSON (default: .basalt/math-repos-watch.json)")
        var state = ".basalt/math-repos-watch.json"

        @Option(name: .customLong("offline-fixture"), help: "Deterministic FrontierMathWatchSnapshot JSON file for offline CI/testing")
        var offlineFixture: String?

        @Option(name: .customLong("format"), help: "Output format: markdown | json (default: markdown)")
        var format: FrontierMathWatchFormat = .markdown

        @Flag(name: .customLong("dry-run"), help: "Do not overwrite the state file")
        var dryRun = false

        @Flag(name: .customLong("catalog"), help: "Print all 9 tracked frontier math repositories and linked #1310 hypotheses without network calls")
        var catalog = false

        mutating func validate() throws {
            if state.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                throw ValidationError("--state must not be empty")
            }
            if let offlineFixture, offlineFixture.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                throw ValidationError("--offline-fixture must not be empty")
            }
        }

        func run() async throws {
            if catalog {
                print(try renderCatalogOutput())
                return
            }
            let report = try await executeWatch()
            print(try renderReportOutput(report))
        }

        func renderCatalogOutput() throws -> String {
            if format == .json {
                let entries = FrontierMathRepoCatalog.entries(for: lab)
                let data = try FrontierMathFileIO.makeEncoder().encode(entries)
                return String(decoding: data, as: UTF8.self)
            }
            return FrontierMathRepoCatalog.renderCatalogMarkdown(filter: lab)
        }

        func executeWatch(clock: @escaping @Sendable () -> Date = { Date() }) async throws -> FrontierMathWatchReport {
            let transport: any FrontierMathFeedTransport
            if let offlineFixture {
                let expanded = (offlineFixture as NSString).expandingTildeInPath
                let fixtureURL = URL(fileURLWithPath: expanded).standardizedFileURL
                transport = try OfflineFixtureFrontierMathTransport.load(
                    from: fixtureURL,
                    under: fixtureURL.deletingLastPathComponent()
                )
            } else {
                transport = GitHubFrontierMathTransport()
            }
            let expandedState = (state as NSString).expandingTildeInPath
            let stateURL = URL(fileURLWithPath: expandedState).standardizedFileURL
            let watcher = FrontierMathWatcher(transport: transport, clock: clock)
            return try await watcher.run(filter: lab, stateURL: stateURL, dryRun: dryRun)
        }

        func renderReportOutput(_ report: FrontierMathWatchReport) throws -> String {
            if format == .json {
                return String(decoding: try report.encodeJSON(), as: UTF8.self)
            }
            return report.renderMarkdown()
        }
    }
}

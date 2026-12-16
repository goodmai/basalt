import ArgumentParser
import BasaltBench
import BasaltCore
import BasaltServer
import Foundation

extension FormalVerifierBackend: ExpressibleByArgument {}

enum FormalAuditOutputFormat: String, Sendable, CaseIterable, ExpressibleByArgument {
    case table
    case json
}

extension BenchCommand {
    struct FormalAudit: AsyncParsableCommand {
        static let configuration = CommandConfiguration(
            commandName: "formal-audit",
            abstract: "Evaluate formal verification & cheat-guard audit benchmarks across supported verifier backends (#1370)"
        )

        @Option(name: .customLong("backend"), help: "Filter tasks by backend: rustc_clippy | verus | kani | lean4 | stainless | coq | quint | foundry | daml")
        var backend: FormalVerifierBackend?

        @Option(name: .customLong("format"), help: "Output format: table | json (default: table)")
        var format: FormalAuditOutputFormat = .table

        @Option(name: .customLong("repair-rounds"), help: "Maximum verify/repair rounds per task (1...16, default: 3)")
        var repairRounds = 3

        @Option(name: .customLong("output"), help: "Write FormalAuditBenchmarkReport JSON to this file (0600 permissions)")
        var outputPath: String?

        @Flag(name: .customLong("offline-synthetic"), help: "Run fast deterministic offline synthetic verification + cheat-guard audit (default)")
        var offlineSynthetic = false

        @Flag(name: .customLong("live"), help: "Run live sandboxed verification using SandboxedFormalVerifierActor")
        var live = false

        mutating func validate() throws {
            guard (1 ... 16).contains(repairRounds) else {
                throw ValidationError("--repair-rounds must lie in 1...16, got \(repairRounds)")
            }
            if offlineSynthetic && live {
                throw ValidationError("--offline-synthetic and --live cannot be combined")
            }
            if let outputPath, outputPath.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                throw ValidationError("--output must not be empty")
            }
        }

        func run() async throws {
            let report = try await executeAudit()
            try writeOutputIfRequested(report)
            print(try renderOutput(report))
        }

        func executeAudit() async throws -> FormalAuditBenchmarkReport {
            let runner: FormalAuditBenchmarkRunner
            if live {
                runner = FormalAuditBenchmarkRunner(
                    verifier: { request in
                        try await SandboxedFormalVerifierActor.shared.verify(request)
                    },
                    modeLabel: "live_sandboxed"
                )
            } else {
                runner = FormalAuditBenchmarkRunner(modeLabel: "offline_synthetic")
            }
            return try await runner.run(
                tasks: FormalAuditSuite.allTasks,
                backend: backend,
                maxRepairRounds: repairRounds
            )
        }

        func renderOutput(_ report: FormalAuditBenchmarkReport) throws -> String {
            switch format {
            case .json:
                return String(decoding: try report.encodeJSON(), as: UTF8.self)
            case .table:
                return report.renderMarkdownTable()
            }
        }

        func writeOutputIfRequested(_ report: FormalAuditBenchmarkReport) throws {
            guard let outputPath else { return }
            let expanded = (outputPath as NSString).expandingTildeInPath
            let url = URL(fileURLWithPath: expanded).standardizedFileURL
            let data = try report.encodeJSON()
            try FrontierMathFileIO.writePrivateRegularFile(data, to: url)
        }
    }
}

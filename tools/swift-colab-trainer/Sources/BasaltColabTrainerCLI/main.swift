import ColabTrainerCore
import ColabTrainerRuntime
import Foundation
import Synchronization
#if canImport(Darwin)
import Darwin
#elseif canImport(Glibc)
import Glibc
#elseif canImport(Musl)
import Musl
#endif

private let terminateRequested = Atomic<Int32>(0)

private func handleSignal(_: Int32) {
    terminateRequested.store(1, ordering: .relaxed)
}

@main
struct BasaltColabTrainerCLI {
    private static let maxConfigBytes = 1_048_576

    static func main() async {
        signal(SIGTERM, handleSignal)
        signal(SIGINT, handleSignal)
        signal(SIGPIPE, SIG_IGN)
        let args = Array(CommandLine.arguments.dropFirst())
        guard let command = args.first else {
            printUsage()
            exit(2)
        }
        do {
            switch command {
            case "self-check":
                try await runSelfCheck()
            case "verify-adapters":
                let config = try loadConfig(from: args, fallbackMode: .bench, requireModeMatch: false)
                let deps = try DefaultAdapterRegistry.buildDependencies(from: config)
                print("adapters_ok compute=\(deps.backend.name) synthetic=\(deps.backend.isSyntheticReference) checkpoint=\(deps.checkpointStore.name) collector=\(deps.telemetryCollector.name) sink=\(deps.telemetrySink.name)")
            case "train", "finetune", "telemetry", "bench":
                let mode = TrainerMode(rawValue: command) ?? .train
                let config = try loadConfig(from: args, fallbackMode: mode, requireModeMatch: true)
                let deadline = try parseValidatedDeadline(in: args)
                let deps = try DefaultAdapterRegistry.buildDependencies(from: config)
                let orchestrator = TrainerOrchestrator(config: config, dependencies: deps) {
                    terminateRequested.load(ordering: .relaxed) != 0
                }
                let summary = try await orchestrator.run(deadlineSeconds: deadline)
                let json = try JSONEncoder().encode(summary)
                print(String(decoding: json, as: UTF8.self))
                if summary.status.hasPrefix("aborted:") { exit(1) }
                if summary.status == "cancelled" { exit(130) }
            default:
                printUsage()
                exit(2)
            }
        } catch {
            FileHandle.standardError.write(Data("error: \(error)\n".utf8))
            exit(1)
        }
    }

    private static func loadConfig(from args: [String], fallbackMode: TrainerMode, requireModeMatch: Bool) throws -> TrainerConfig {
        let dryRun = args.contains("--dry-run")
        if let path = try parseOptionalString(flag: "--config", in: args) {
            let data = try AtomicFileOps.readBoundedFile(atPath: path, maxBytes: maxConfigBytes)
            let decoded = try JSONDecoder().decode(TrainerConfig.self, from: data)
            if requireModeMatch && decoded.mode != fallbackMode {
                throw ColabTrainerError.invalidConfiguration("CLI command '\(fallbackMode.rawValue)' conflicts with config mode '\(decoded.mode.rawValue)'")
            }
            return dryRun && !decoded.dryRun ? try decoded.withDryRun(true) : decoded
        }
        let steps = try parseValidatedSteps(in: args)
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("basalt-colab-\(UUID().uuidString)")
        let identity = try RunIdentityConfig(runID: "cli-\(fallbackMode.rawValue)", mode: fallbackMode, dryRun: dryRun)
        let hyper = try TrainingHyperparameters(totalSteps: steps, checkpointInterval: max(1, min(2, steps)), telemetryInterval: 1, learningRate: 1e-3, batchSize: 4, seqLength: 128)
        return try TrainerConfig(
            identity: identity,
            hyperparameters: hyper,
            adapters: AdapterSelection(sink: .jsonlSpool),
            transport: HostTransportConfig(endpointURL: nil),
            watchdog: WatchdogThresholds(),
            paths: TrainerPaths(checkpointDirectory: dir.appendingPathComponent("ckpt").path, spoolPath: dir.appendingPathComponent("spool.jsonl").path)
        )
    }

    private static func runSelfCheck() async throws {
        let tempRoot = FileManager.default.temporaryDirectory.appendingPathComponent("basalt-self-check-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: tempRoot) }
        guard PureCrypto.sha256Hex(Data("abc".utf8)) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad" else {
            throw ColabTrainerError.checkpointCorrupted("sha256 self-check mismatch")
        }
        let identity = try RunIdentityConfig(runID: "self-check", mode: .train)
        let hyper = try TrainingHyperparameters(totalSteps: 4, checkpointInterval: 2, telemetryInterval: 1, learningRate: 5e-3, batchSize: 2, seqLength: 64)
        let cfg = try TrainerConfig(
            identity: identity,
            hyperparameters: hyper,
            adapters: AdapterSelection(sink: .jsonlSpool),
            transport: HostTransportConfig(endpointURL: nil),
            watchdog: WatchdogThresholds(),
            paths: TrainerPaths(checkpointDirectory: tempRoot.appendingPathComponent("ckpt").path, spoolPath: tempRoot.appendingPathComponent("spool.jsonl").path)
        )
        let deps = try DefaultAdapterRegistry.buildDependencies(from: cfg)
        let summary = try await TrainerOrchestrator(config: cfg, dependencies: deps).run()
        guard summary.status == "completed", summary.metrics.completedSteps == 4, summary.faults.checkpointsSaved == 2 else {
            throw ColabTrainerError.ioFailure("self-check summary unexpected: \(summary)")
        }
        print("self_check_ok sha256=ok steps=\(summary.metrics.completedSteps) ckpts=\(summary.faults.checkpointsSaved) synthetic=\(summary.metrics.syntheticMetrics)")
    }

    private static func parseOptionalString(flag: String, in args: [String]) throws(ColabTrainerError) -> String? {
        guard let idx = args.firstIndex(of: flag) else { return nil }
        guard idx + 1 < args.count else { throw .invalidConfiguration("missing value for \(flag)") }
        return args[idx + 1]
    }

    private static func parseValidatedSteps(in args: [String]) throws(ColabTrainerError) -> Int {
        guard let raw = try parseOptionalString(flag: "--steps", in: args) else { return 5 }
        guard let value = Int(raw), value >= 1 else { throw .invalidConfiguration("invalid --steps value '\(raw)'") }
        return value
    }

    private static func parseValidatedDeadline(in args: [String]) throws(ColabTrainerError) -> Double? {
        guard let raw = try parseOptionalString(flag: "--deadline-seconds", in: args) else { return nil }
        guard let value = Double(raw), value.isFinite, value > 0.0 else {
            throw .invalidConfiguration("invalid --deadline-seconds value '\(raw)'")
        }
        return value
    }

    private static func printUsage() {
        FileHandle.standardError.write(Data("usage: basalt-colab-trainer <train|finetune|telemetry|bench|verify-adapters|self-check> [--config path] [--steps n] [--dry-run] [--deadline-seconds s]\n".utf8))
    }
}

import ArgumentParser
import BasaltEnvs
import BasaltSolver
import BasaltSolverMLX
import Foundation

extension SolverCommand {
    struct Engines: AsyncParsableCommand {
        static let configuration = CommandConfiguration(
            commandName: "engines",
            abstract: "Discover, probe, and run SPRT gauntlets with external UCI chess engines",
            subcommands: [List.self, Probe.self, Match.self, Gauntlet.self],
            defaultSubcommand: List.self
        )

        struct List: AsyncParsableCommand {
            static let configuration = CommandConfiguration(
                commandName: "list",
                abstract: "Discover installed open-source UCI chess binaries"
            )

            @Flag(name: .long, help: "Output JSON.")
            var json: Bool = false

            mutating func run() async throws {
                let engines = UCIChessEngineRegistry.discover()
                if json {
                    let encoder = JSONEncoder()
                    encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
                    let data = try encoder.encode(engines)
                    print(String(decoding: data, as: UTF8.self))
                    return
                }
                if engines.isEmpty {
                    print("No UCI engines found in \(UCIChessEngineRegistry.defaultSearchDirectories.joined(separator: ", "))")
                    return
                }
                for item in engines {
                    print("\(item.family.rawValue)\t\(item.binaryName)\t\(item.executablePath)")
                }
            }
        }

        struct Probe: AsyncParsableCommand {
            static let configuration = CommandConfiguration(
                commandName: "probe",
                abstract: "Probe a UCI chess engine for id name and capabilities"
            )

            @Option(name: .long, help: "Engine binary path or discovered family name.")
            var engine: String

            @Option(name: .long, help: "Optional weights file for lc0/maia.")
            var weights: String?

            @Option(name: .long, help: "Handshake timeout in milliseconds.")
            var timeoutMs: Int = 3_000

            mutating func validate() throws {
                if timeoutMs < 50 {
                    throw ValidationError("--timeout-ms must be at least 50")
                }
            }

            mutating func run() async throws {
                let resolved = try SolverUCICLIHelper.resolveEngine(spec: engine, weightsPath: weights)
                let id = try await ExternalUCIChessEngine.probe(
                    executablePath: resolved.path,
                    arguments: resolved.arguments,
                    timeoutMs: timeoutMs
                )
                print("UCI_PROBE name=\"\(id.name)\" author=\"\(id.author ?? "")\" chess960=\(id.supportsChess960) multipv=\(id.supportsMultiPV) wdl=\(id.supportsWDL) limitStrength=\(id.supportsLimitStrength) options=\(id.options.count)")
            }
        }
    }
}

extension SolverCommand.Engines {
    struct Match: AsyncParsableCommand {
            static let configuration = CommandConfiguration(
                commandName: "match",
                abstract: "Run a paired-opening match between two UCI engines or Basalt deep search"
            )

            @Option(name: .long, help: "Engine A path/family or 'basalt'.")
            var engineA: String = "basalt"

            @Option(name: .long, help: "Engine B path/family.")
            var engineB: String

            @Option(name: .long, help: "Number of opening pairs.")
            var pairs: Int = 10

            @Option(name: .long, help: "Concurrent boards (1-10).")
            var boards: Int = 2

            @Option(name: .long, help: "Move time budget in milliseconds.")
            var movetimeMs: Int = 50

            @Flag(name: .long, help: "Enable Chess960 mode.")
            var chess960: Bool = false

            @Option(name: .long, help: "Optional PGN output file path.")
            var pgnOut: String?

            @Option(name: .long, help: "Optional NDJSON output file path.")
            var ndjsonOut: String?

            mutating func validate() throws {
                if pairs < 1 { throw ValidationError("--pairs must be at least 1") }
                if boards < 1 || boards > 10 { throw ValidationError("--boards must be between 1 and 10") }
                if movetimeMs < 5 { throw ValidationError("--movetime-ms must be at least 5") }
            }

            mutating func run() async throws {
                var cfg = ChessArenaMatchConfig(
                    engineAName: engineA,
                    engineBName: engineB,
                    maxBoards: boards,
                    isChess960: chess960
                )
                cfg.stopOnSPRTDecision = false
                let openings = ChessArenaOpeningSeed.defaultOpenings(count: pairs, isChess960: chess960)
                let report = try await SolverUCICLIHelper.executeArena(
                    engineASpec: engineA,
                    engineBSpec: engineB,
                    openings: openings,
                    config: cfg,
                    movetimeMs: movetimeMs
                )
                try SolverUCICLIHelper.writeOutputs(report: report, pgnOut: pgnOut, ndjsonOut: ndjsonOut)
                let s = report.scoreboard
                print("UCI_MATCH w=\(s.winsA) d=\(s.draws) l=\(s.lossesA) elo=\(String(format: "%.1f", report.sprt.eloDelta)) llr=\(String(format: "%.3f", report.sprt.llr)) status=\(report.sprt.status.rawValue)")
            }
        }

        struct Gauntlet: AsyncParsableCommand {
            static let configuration = CommandConfiguration(
                commandName: "gauntlet",
                abstract: "Run an SPRT paired-opening gauntlet against a target UCI chess engine"
            )

            @Option(name: .long, help: "Target UCI engine path or family.")
            var engine: String

            @Option(name: .long, help: "SPRT H0 Elo.")
            var elo0: Double = 0.0

            @Option(name: .long, help: "SPRT H1 Elo.")
            var elo1: Double = 10.0

            @Option(name: .long, help: "Maximum opening pairs.")
            var pairs: Int = 50

            @Option(name: .long, help: "Concurrent boards (1-10).")
            var boards: Int = 2

            @Option(name: .long, help: "Move time budget in milliseconds.")
            var movetimeMs: Int = 50

            @Flag(name: .long, help: "Enable Chess960 mode.")
            var chess960: Bool = false

            mutating func validate() throws {
                if pairs < 1 { throw ValidationError("--pairs must be at least 1") }
                if boards < 1 || boards > 10 { throw ValidationError("--boards must be between 1 and 10") }
                if movetimeMs < 5 { throw ValidationError("--movetime-ms must be at least 5") }
                if elo1 <= elo0 { throw ValidationError("--elo1 must exceed --elo0") }
            }

            mutating func run() async throws {
                var cfg = ChessArenaMatchConfig(
                    engineAName: "basalt",
                    engineBName: engine,
                    maxBoards: boards,
                    sprt: SPRTConfig(elo0: elo0, elo1: elo1),
                    isChess960: chess960
                )
                cfg.stopOnSPRTDecision = true
                let openings = ChessArenaOpeningSeed.defaultOpenings(count: pairs, isChess960: chess960)
                let report = try await SolverUCICLIHelper.executeArena(
                    engineASpec: "basalt",
                    engineBSpec: engine,
                    openings: openings,
                    config: cfg,
                    movetimeMs: movetimeMs
                )
                let s = report.scoreboard
                print("UCI_GAUNTLET w=\(s.winsA) d=\(s.draws) l=\(s.lossesA) llr=\(String(format: "%.3f", report.sprt.llr)) status=\(report.sprt.status.rawValue) early=\(report.stoppedEarly)")
            }
        }
}

enum SolverUCICLIHelper {
    static func resolveEngine(
        spec: String,
        weightsPath: String? = nil
    ) throws -> (path: String, arguments: [String]) {
        let lower = spec.lowercased()
        if let family = UCIChessEngineFamily(rawValue: lower), family != .custom {
            let lookupFamily: UCIChessEngineFamily = (family == .maia) ? .lc0 : family
            let discovered = UCIChessEngineRegistry.discover().first { $0.family == family || $0.family == lookupFamily }
            guard let discovered else {
                throw ValidationError("No '\(spec)' binary found in \(UCIChessEngineRegistry.defaultSearchDirectories.joined(separator: ", "))")
            }
            return (discovered.executablePath, family.defaultArguments(weightsPath: weightsPath))
        }
        let policy = UCIChessSandboxPolicy()
        let verified = try policy.validateExecutable(at: spec)
        let args = weightsPath.map { ["--weights=\($0)"] } ?? []
        return (verified, args)
    }

    static func executeArena(
        engineASpec: String,
        engineBSpec: String,
        openings: [ChessArenaOpeningSeed],
        config: ChessArenaMatchConfig,
        movetimeMs: Int
    ) async throws -> ChessArenaMatchReport {
        let resolved = try await resolveArenaSelector(spec: engineASpec, config: config, movetimeMs: movetimeMs)
        defer { await withTaskCancellationShield { await resolved.cleanup() } }
        return try await runMatchAgainstOpponent(
            selectorA: resolved.selector,
            opponentSpec: engineBSpec,
            openings: openings,
            config: config,
            movetimeMs: movetimeMs
        )
    }

    static func runMatchAgainstOpponent(
        selectorA: any LichessMoveSelector,
        opponentSpec: String,
        openings: [ChessArenaOpeningSeed],
        config: ChessArenaMatchConfig,
        movetimeMs: Int
    ) async throws -> ChessArenaMatchReport {
        let resolvedB = try await resolveArenaSelector(spec: opponentSpec, config: config, movetimeMs: movetimeMs)
        defer { await withTaskCancellationShield { await resolvedB.cleanup() } }
        return try await ChessSPRTArena.runMatch(
            engineA: selectorA,
            engineB: resolvedB.selector,
            openings: openings,
            config: config
        )
    }

    private static func resolveArenaSelector(
        spec: String,
        config: ChessArenaMatchConfig,
        movetimeMs: Int
    ) async throws -> (selector: any LichessMoveSelector, cleanup: @Sendable () async -> Void) {
        let lower = spec.lowercased()
        if lower == "basalt" || lower == "basalt-pesto" {
            return (LichessDeepChessSelector(fixedMoveBudgetMs: movetimeMs), {})
        }
        if lower.hasPrefix("basalt-nnue:") {
            let rawPath = String(spec.dropFirst("basalt-nnue:".count))
            let expanded = (rawPath as NSString).expandingTildeInPath
            let loaded = try TrainedChessNNUE.load(from: URL(fileURLWithPath: expanded))
            return (
                LichessDeepChessSelector(
                    searchConfig: ChessDeepSearchConfig(nnue: loaded),
                    fixedMoveBudgetMs: movetimeMs
                ),
                {}
            )
        }
        if lower.hasPrefix("native:") {
            let rawPath = String(spec.dropFirst("native:".count))
            let expanded = (rawPath as NSString).expandingTildeInPath
            let actor = try NativeChessModelActor.load(from: URL(fileURLWithPath: expanded))
            let selector = NativeChessMoveSelector(actor: actor, defaultMoveTimeMs: movetimeMs)
            return (selector, { await selector.releaseResources() })
        }
        var engineSpec = spec
        var limitElo: Int?
        if lower.hasPrefix("stockfish:elo="), let elo = Int(lower.dropFirst("stockfish:elo=".count)) {
            engineSpec = "stockfish"
            limitElo = elo
        }
        let resolved = try resolveEngine(spec: engineSpec)
        let limit = UCIChessSearchLimits(moveTimeMs: movetimeMs)
        var extConfig = ExternalUCIChessConfig(
            engineName: spec,
            isChess960: config.isChess960,
            defaultLimits: limit
        )
        if let limitElo {
            extConfig.limitStrength = true
            extConfig.targetElo = limitElo
        }
        let ext = ExternalUCIChessEngine(
            executablePath: resolved.path,
            arguments: resolved.arguments,
            config: extConfig
        )
        return (ext, { await ext.close() })
    }

    static func writeOutputs(report: ChessArenaMatchReport, pgnOut: String?, ndjsonOut: String?) throws {
        if let pgnOut, !pgnOut.isEmpty {
            let url = URL(fileURLWithPath: pgnOut)
            try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
            try report.scoreboard.toPGN().write(to: url, atomically: true, encoding: .utf8)
        }
        if let ndjsonOut, !ndjsonOut.isEmpty {
            let url = URL(fileURLWithPath: ndjsonOut)
            try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
            try report.scoreboard.toNDJSON().write(to: url, atomically: true, encoding: .utf8)
        }
    }
}

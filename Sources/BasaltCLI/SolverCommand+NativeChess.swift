import ArgumentParser
import BasaltBench
import BasaltCore
import BasaltEnvs
import BasaltSolver
import BasaltSolverMLX
import Foundation

extension SolverCommand {
    struct NativeChessOptions: ParsableArguments {
        @Option(name: .long, help: "Path to native open-source chess model weights (.nnue, .pb.gz, .pb, .nn, .net, .safetensors).")
        var nativeModel: String

        @Option(name: .long, help: "Family override: auto | stockfish | lc0 | maia | maia2 | berserk | koivisto | clover | searchless.")
        var family: String = "auto"

        @Option(name: .long, help: "Self Elo rating for Maia/Maia-2 conditioning.")
        var selfElo: Int = 1500

        @Option(name: .long, help: "Opponent Elo rating for Maia-2 conditioning.")
        var oppElo: Int = 1500

        @Option(name: .long, help: "Sampling temperature (0 = greedy).")
        var temperature: Float = 0

        @Option(name: .long, help: "Optional RNG seed for stochastic Maia sampling.")
        var seed: UInt64?

        @Option(name: .long, help: "Search depth override (0 = family default).")
        var searchDepth: Int = 0

        @Option(name: .long, help: "Search threads.")
        var threads: Int = 1

        func resolveURL() throws -> URL {
            let expanded = (nativeModel as NSString).expandingTildeInPath
            let url = URL(fileURLWithPath: expanded)
            guard FileManager.default.fileExists(atPath: url.path) else {
                throw ValidationError("Native chess model file not found: \(url.path)")
            }
            return url
        }

        func buildOptions() throws -> NativeChessModelOptions {
            let trimmed = family.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
            let resolvedFamily: NativeChessModelFamily?
            if trimmed == "auto" || trimmed.isEmpty {
                resolvedFamily = nil
            } else if let parsed = NativeChessModelFamily(rawValue: trimmed) {
                resolvedFamily = parsed
            } else {
                throw ValidationError("Unsupported native chess family '\(family)'")
            }
            if temperature < 0 { throw ValidationError("--temperature must be >= 0") }
            if searchDepth < 0 { throw ValidationError("--search-depth must be >= 0") }
            if threads < 1 || threads > 12 { throw ValidationError("--threads must be between 1 and 12") }
            var opts = NativeChessModelOptions(
                family: resolvedFamily,
                selfElo: selfElo,
                opponentElo: oppElo,
                temperature: temperature,
                seed: seed,
                searchDepth: searchDepth
            )
            opts.threads = threads
            return opts
        }
    }

    struct NativeChess: AsyncParsableCommand {
        static let configuration = CommandConfiguration(
            commandName: "chess",
            abstract: "Evaluate and match native in-process open-source chess models (Stockfish, Lc0, Maia, Maia-2, Berserk, Koivisto, Clover, Searchless)",
            subcommands: [Probe.self, Eval.self, Play.self, Match.self],
            defaultSubcommand: Eval.self
        )
    }
}

extension SolverCommand.NativeChess {
    struct Probe: AsyncParsableCommand {
        static let configuration = CommandConfiguration(abstract: "Inspect a native chess model checkpoint in-process")

        @OptionGroup
        var modelOpts: SolverCommand.NativeChessOptions

        @Flag(name: .long, help: "Output JSON.")
        var json: Bool = false

        mutating func run() async throws {
            let url = try modelOpts.resolveURL()
            let opts = try modelOpts.buildOptions()
            let desc = try await GPULock.withLock {
                let actor = try NativeChessModelActor.load(from: url, options: opts)
                let d = await actor.describe()
                await actor.releaseResources()
                return d
            }
            if json {
                let encoder = JSONEncoder()
                encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
                print(String(decoding: try encoder.encode(desc), as: UTF8.self))
                return
            }
            print("NATIVE_CHESS_PROBE family=\(desc.family.rawValue) backend=\(desc.backend) summary=\"\(desc.parameterSummary)\"")
        }
    }

    struct Eval: AsyncParsableCommand {
        static let configuration = CommandConfiguration(abstract: "Evaluate a FEN position with a native in-process chess model")

        @OptionGroup
        var modelOpts: SolverCommand.NativeChessOptions

        @Option(name: .long, help: "FEN position to evaluate (defaults to chess starting position).")
        var fen: String?

        @Option(name: .long, help: "Top-N policy moves to display.")
        var topK: Int = 5

        mutating func run() async throws {
            let url = try modelOpts.resolveURL()
            let opts = try modelOpts.buildOptions()
            let position = try fen.map { try Chess(fen: $0) } ?? Chess()
            let k = max(1, topK)
            let (desc, evalRes) = try await GPULock.withLock {
                let actor = try NativeChessModelActor.load(from: url, options: opts)
                let d = await actor.describe()
                let e = try await actor.evaluate(position: position)
                await actor.releaseResources()
                return (d, e)
            }
            let wdlText: String
            if let wdl = evalRes.wdl {
                wdlText = String(format: "W=%.4f/D=%.4f/L=%.4f/WL=%.5f", wdl.win, wdl.draw, wdl.loss, wdl.winMinusLoss)
            } else {
                wdlText = "none"
            }
            print("NATIVE_CHESS_EVAL family=\(desc.family.rawValue) best=\(evalRes.bestUCI ?? "-") cp=\(evalRes.scoreCentipawns) wdl=\(wdlText) nodes=\(evalRes.evaluatedNodes)")
            let sortedPolicy = evalRes.policyByAction.sorted { $0.value > $1.value }.prefix(k)
            for (action, prob) in sortedPolicy {
                if let uci = position.uci(forAction: action) {
                    let padded = uci.padding(toLength: 6, withPad: " ", startingAt: 0)
                    print(String(format: "  policy %@ %.4f", padded, prob))
                }
            }
        }
    }

    struct Play: AsyncParsableCommand {
        static let configuration = CommandConfiguration(abstract: "Select one move from a FEN position in-process")

        @OptionGroup
        var modelOpts: SolverCommand.NativeChessOptions

        @Option(name: .long, help: "FEN position (defaults to chess starting position).")
        var fen: String?

        @Option(name: .long, help: "Time budget in milliseconds.")
        var movetimeMs: Int = 50

        mutating func run() async throws {
            if movetimeMs < 5 { throw ValidationError("--movetime-ms must be at least 5") }
            let url = try modelOpts.resolveURL()
            let opts = try modelOpts.buildOptions()
            let position = try fen.map { try Chess(fen: $0) } ?? Chess()
            let budget = movetimeMs
            let choice = try await GPULock.withLock {
                let actor = try NativeChessModelActor.load(from: url, options: opts)
                let c = try await actor.selectMove(position: position, movetimeMs: budget)
                await actor.releaseResources()
                return c
            }
            print(String(format: "NATIVE_CHESS_PLAY uci=%@ cp=%.0f depth=%d elapsed_ms=%.2f", choice.uci, choice.searchScoreCp, choice.depthBin, choice.elapsedMs))
        }
    }

    struct Match: AsyncParsableCommand {
        static let configuration = CommandConfiguration(abstract: "Run a paired-opening match between a native model and basalt, another native:path, or a UCI engine")

        @OptionGroup
        var modelOpts: SolverCommand.NativeChessOptions

        @Option(name: .long, help: "Opponent: basalt | native:<path> | UCI engine family/path.")
        var opponent: String = "basalt"

        @Option(name: .long, help: "Number of opening pairs.")
        var pairs: Int = 1

        @Option(name: .long, help: "Concurrent boards (1-10).")
        var boards: Int = 1

        @Option(name: .long, help: "Move time budget in milliseconds.")
        var movetimeMs: Int = 50

        @Flag(name: .long, help: "Enable Chess960 mode.")
        var chess960: Bool = false

        mutating func validate() throws {
            if pairs < 1 { throw ValidationError("--pairs must be at least 1") }
            if boards < 1 || boards > 10 { throw ValidationError("--boards must be between 1 and 10") }
            if movetimeMs < 5 { throw ValidationError("--movetime-ms must be at least 5") }
        }

        mutating func run() async throws {
            let url = try modelOpts.resolveURL()
            let opts = try modelOpts.buildOptions()
            let oppSpec = opponent
            let pairCount = pairs
            let boardCount = boards
            let moveBudget = movetimeMs
            let frc = chess960
            let report = try await GPULock.withLock {
                let nativeA = try NativeChessModelActor.load(from: url, options: opts)
                let selectorA = NativeChessMoveSelector(actor: nativeA, defaultMoveTimeMs: moveBudget)
                let descA = await nativeA.describe()
                defer {
                    await withTaskCancellationShield {
                        await selectorA.releaseResources()
                    }
                }
                let cfg = ChessArenaMatchConfig(
                    engineAName: "native-\(descA.family.rawValue)",
                    engineBName: oppSpec,
                    maxBoards: boardCount,
                    isChess960: frc
                )
                let openings = ChessArenaOpeningSeed.defaultOpenings(count: pairCount, isChess960: frc)
                return try await SolverUCICLIHelper.runMatchAgainstOpponent(
                    selectorA: selectorA,
                    opponentSpec: oppSpec,
                    openings: openings,
                    config: cfg,
                    movetimeMs: moveBudget
                )
            }
            let s = report.scoreboard
            print("NATIVE_CHESS_MATCH a=\(report.config.engineAName) b=\(report.config.engineBName) w=\(s.winsA) d=\(s.draws) l=\(s.lossesA) games=\(s.games.count) elo=\(String(format: "%.1f", report.sprt.eloDelta))")
        }
    }
}

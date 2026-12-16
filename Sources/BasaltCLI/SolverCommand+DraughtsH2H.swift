import ArgumentParser
import BasaltEnvs
import BasaltSolver
import Foundation

private protocol DraughtsH2HBoard {
    init()
    var outcome: EnvOutcome { get }
    var firstPlayerToMove: Bool { get }
    var legalMask: ActionMask { get }
    var repetitionKey: UInt64 { get }
    mutating func step(_ action: Int) throws(EnvError) -> StepResult
    func searchBest(config: DraughtsSearchConfig, history: [UInt64], table: inout DraughtsTranspositionTable, nnue: DraughtsNNUE?) -> Int?
}

extension Draughts100: DraughtsH2HBoard {
    var repetitionKey: UInt64 { DraughtsDeepSearch.repetitionHash(for: self) }

    func searchBest(config: DraughtsSearchConfig, history: [UInt64], table: inout DraughtsTranspositionTable, nnue: DraughtsNNUE?) -> Int? {
        DraughtsDeepSearch.search(self, config: config, historyHashes: history, table: &table, nnue: nnue).bestAction
    }
}

extension Checkers: DraughtsH2HBoard {
    var repetitionKey: UInt64 { DraughtsDeepSearch.repetitionHash(for: self) }

    func searchBest(config: DraughtsSearchConfig, history: [UInt64], table: inout DraughtsTranspositionTable, nnue: DraughtsNNUE?) -> Int? {
        DraughtsDeepSearch.search(self, config: config, historyHashes: history, table: &table, nnue: nnue).bestAction
    }
}

extension SolverCommand {
    struct DraughtsH2H: AsyncParsableCommand {
        static let configuration = CommandConfiguration(
            commandName: "draughts-h2h",
            abstract: "Run paired head-to-head DraughtsNNUE vs handcrafted search matches"
        )

        @Option(name: .long, help: "Variant: draughts100 | checkers.")
        var variant: String = "draughts100"

        @Option(name: .long, help: "Path to draughts_nnue.safetensors.")
        var nnue: String

        @Option(name: .long, help: "Number of paired color-swapped openings.")
        var pairs: Int = 10

        @Option(name: .long, help: "Move time budget in milliseconds.")
        var movetimeMs: Int = 30

        @Option(name: .long, help: "Maximum search depth.")
        var maxDepth: Int = 18

        @Option(name: .long, help: "Maximum turns per game.")
        var maxPlies: Int = 160

        mutating func validate() throws {
            let lower = variant.lowercased()
            guard lower == "draughts100" || lower == "checkers" else {
                throw ValidationError("Unsupported --variant '\(variant)'; expected draughts100 or checkers")
            }
            if pairs < 1 { throw ValidationError("--pairs must be at least 1") }
            if movetimeMs < 5 { throw ValidationError("--movetime-ms must be at least 5") }
            if maxDepth < 1 || maxDepth > 30 { throw ValidationError("--max-depth must be between 1 and 30") }
        }

        mutating func run() async throws {
            let expanded = (nnue as NSString).expandingTildeInPath
            let loaded = try DraughtsNNUE.load(from: URL(fileURLWithPath: expanded))
            let cfg = DraughtsSearchConfig(maxDepth: maxDepth, minDepth: 1, timeLimit: .milliseconds(movetimeMs))
            let lower = variant.lowercased()
            let stats = if lower == "draughts100" {
                try runSeries(boardType: Draughts100.self, nnue: loaded, cfg: cfg)
            } else {
                try runSeries(boardType: Checkers.self, nnue: loaded, cfg: cfg)
            }
            let sprt = SPRTCalculator.evaluateTrinomial(
                wins: stats.wins, draws: stats.draws, losses: stats.losses, config: SPRTConfig()
            )
            let total = Double(max(1, stats.wins + stats.draws + stats.losses))
            let score = (Double(stats.wins) + 0.5 * Double(stats.draws)) / total
            let decisive = stats.wins + stats.losses
            let decisiveRate = decisive > 0 ? Double(stats.wins) / Double(decisive) : 0.5
            let scoreText = String(format: "%.3f", score)
            let decText = String(format: "%.3f", decisiveRate)
            let eloText = String(format: "%+.1f", sprt.eloDelta)
            print(
                "DRAUGHTS_H2H variant=\(lower) pairs=\(pairs) movetimeMs=\(movetimeMs) "
                    + "w=\(stats.wins) d=\(stats.draws) l=\(stats.losses) "
                    + "score=\(scoreText) decisive=\(decText) elo=\(eloText)"
            )
        }

        private func runSeries<B: DraughtsH2HBoard>(
            boardType _: B.Type,
            nnue: DraughtsNNUE,
            cfg: DraughtsSearchConfig
        ) throws -> (wins: Int, draws: Int, losses: Int) {
            var wins = 0
            var draws = 0
            var losses = 0
            for seed in 0 ..< pairs {
                for nnueFirst in [true, false] {
                    let result = try playSingle(boardType: B.self, seed: seed, nnueFirst: nnueFirst, nnue: nnue, cfg: cfg)
                    if result > 0 { wins += 1 } else if result < 0 { losses += 1 } else { draws += 1 }
                }
            }
            return (wins, draws, losses)
        }

        private func playSingle<B: DraughtsH2HBoard>(
            boardType _: B.Type,
            seed: Int,
            nnueFirst: Bool,
            nnue: DraughtsNNUE,
            cfg: DraughtsSearchConfig
        ) throws -> Int {
            var pos = B()
            for ply in 0 ..< 2 where pos.outcome == .ongoing {
                let count = pos.legalMask.count
                guard count > 0, let act = pos.legalMask.action(atRank: (seed * 7 + ply * 11) % count) else { break }
                _ = try pos.step(act)
            }
            var nnueTable = DraughtsTranspositionTable()
            var baseTable = DraughtsTranspositionTable()
            var hashes = [pos.repetitionKey]
            for _ in 0 ..< maxPlies where pos.outcome == .ongoing {
                let useNNUE = pos.firstPlayerToMove == nnueFirst
                let act = useNNUE
                    ? pos.searchBest(config: cfg, history: hashes, table: &nnueTable, nnue: nnue)
                    : pos.searchBest(config: cfg, history: hashes, table: &baseTable, nnue: nil)
                guard let act else { break }
                let step = try pos.step(act)
                if step.sideToMoveChanged { hashes.append(pos.repetitionKey) }
            }
            guard pos.outcome == .sideToMoveLost else { return 0 }
            let firstWon = !pos.firstPlayerToMove
            return (firstWon == nnueFirst) ? 1 : -1
        }
    }
}

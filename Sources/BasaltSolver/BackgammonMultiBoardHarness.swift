import BasaltEnvs
import Foundation

public struct BackgammonTableLease: Sendable {
    public let table: BackgammonTranspositionTable
    public let epoch: UInt64

    public init(table: BackgammonTranspositionTable, epoch: UInt64) {
        self.table = table
        self.epoch = epoch
    }
}

public actor BackgammonTableStore {
    private struct Slot {
        var table: BackgammonTranspositionTable
        var lastUsed: UInt64
    }

    public let maxGames: Int
    public let tableSizePowerOfTwo: Int
    private var slots: [String: Slot] = [:]
    private var epochs: [String: UInt64] = [:]
    private var tick: UInt64 = 0
    private var nextEpoch: UInt64 = 1

    public init(maxGames: Int = 16, tableSizePowerOfTwo: Int = 13) {
        self.maxGames = max(1, maxGames)
        self.tableSizePowerOfTwo = max(6, min(19, tableSizePowerOfTwo))
    }

    public var activeSlotCount: Int { slots.count }

    public func checkout(gameId: String) -> BackgammonTableLease {
        let epoch: UInt64
        if let existingEpoch = epochs[gameId] {
            epoch = existingEpoch
        } else {
            epoch = nextEpoch
            nextEpoch &+= 1
            epochs[gameId] = epoch
        }
        if let existing = slots.removeValue(forKey: gameId) {
            return BackgammonTableLease(table: existing.table, epoch: epoch)
        }
        return BackgammonTableLease(
            table: BackgammonTranspositionTable(sizePowerOfTwo: tableSizePowerOfTwo),
            epoch: epoch
        )
    }

    public func checkin(gameId: String, table: consuming BackgammonTranspositionTable, epoch: UInt64) {
        guard epochs[gameId] == epoch else { return }
        tick &+= 1
        slots[gameId] = Slot(table: table, lastUsed: tick)
        evictIfNeeded()
    }

    public func finishGame(gameId: String) {
        slots.removeValue(forKey: gameId)
        epochs.removeValue(forKey: gameId)
    }

    private func evictIfNeeded() {
        while slots.count > maxGames {
            var oldestKey: String?
            var oldestTick = UInt64.max
            for (key, slot) in slots where slot.lastUsed < oldestTick {
                oldestTick = slot.lastUsed
                oldestKey = key
            }
            guard let victim = oldestKey else { break }
            slots.removeValue(forKey: victim)
            epochs.removeValue(forKey: victim)
        }
    }
}

public struct BackgammonBoardSpec: Sendable, Codable, Equatable {
    public let gameId: String
    public let variant: BackgammonVariant
    public let seed: UInt64
    public let whiteConfig: BackgammonSearchConfig
    public let blackConfig: BackgammonSearchConfig
    public let doublingCube: Int

    public static let defaultWhiteConfig = BackgammonSearchConfig(plyDepth: 2, topKCandidates: 6)
    public static let defaultBlackConfig = BackgammonSearchConfig(plyDepth: 1, topKCandidates: 6)

    public init(
        gameId: String,
        variant: BackgammonVariant,
        seed: UInt64,
        whiteConfig: BackgammonSearchConfig = BackgammonBoardSpec.defaultWhiteConfig,
        blackConfig: BackgammonSearchConfig = BackgammonBoardSpec.defaultBlackConfig,
        doublingCube: Int = 1
    ) {
        self.gameId = gameId
        self.variant = variant
        self.seed = seed
        self.whiteConfig = whiteConfig
        self.blackConfig = blackConfig
        self.doublingCube = doublingCube
    }
}

public struct BackgammonTrajectoryRecord: Sendable, Codable, Equatable {
    public let gameId: String
    public let variant: String
    public let ply: Int
    public let sideToMove: UInt8
    public let observationTokens: [UInt8]
    public let goalTokens: [UInt8]
    public let rollHigh: UInt8
    public let rollLow: UInt8
    public let chosenMoveNotation: String
    public let steps: [BackgammonStep]
    public let expectedEquity: Double
    public let equity5Outcome: [Double]
    public let outcomePoints: Int
    public let outcomeWonByMover: Bool
}

public struct BackgammonBoardMatchResult: Sendable, Codable, Equatable {
    public let gameId: String
    public let variant: BackgammonVariant
    public let pliesPlayed: Int
    public let outcome: BackgammonOutcome
    public let illegalMovesAttempted: Int
    public let trajectory: [BackgammonTrajectoryRecord]
}

public struct BackgammonTenBoardSummary: Sendable, Codable, Equatable {
    public let results: [BackgammonBoardMatchResult]
    public let whiteWins: Int
    public let blackWins: Int
    public let unfinished: Int
    public let whitePoints: Int
    public let blackPoints: Int
    public let totalIllegalMoves: Int
    public let totalTrajectoryRecords: Int
}

public struct BackgammonTenBoardHarness: Sendable {
    public let store: BackgammonTableStore

    public init(maxGames: Int = 16, tableSizePowerOfTwo: Int = 13) {
        self.store = BackgammonTableStore(maxGames: maxGames, tableSizePowerOfTwo: tableSizePowerOfTwo)
    }

    public init(store: BackgammonTableStore) {
        self.store = store
    }

    public func selectMove<E: BackgammonLeafEvaluator>(
        gameId: String,
        position: BackgammonNardeEnv,
        roll: BackgammonDiceRoll,
        config: BackgammonSearchConfig,
        evaluator: E
    ) async -> BackgammonSearchResult {
        let lease = await store.checkout(gameId: gameId)
        var table = lease.table
        let result = BackgammonExpectiminimax.search(
            position: position,
            roll: roll,
            config: config,
            table: &table,
            evaluator: evaluator
        )
        let returned = table
        await withTaskCancellationShield {
            await store.checkin(gameId: gameId, table: returned, epoch: lease.epoch)
        }
        return result
    }

    public func playSingleBoard<E: BackgammonLeafEvaluator>(
        spec: BackgammonBoardSpec,
        maxPlies: Int = 240,
        recordTrajectory: Bool = true,
        evaluator: E
    ) async -> BackgammonBoardMatchResult {
        var env = BackgammonNardeEnv(variant: spec.variant, doublingCube: spec.doublingCube)
        var rng = EnvRNG(seed: spec.seed)
        var pending: [PendingStep] = []
        var illegalAttempts = 0
        var plies = 0
        while !env.outcome.isTerminal && plies < maxPlies {
            let roll = BackgammonDiceRoll.random(using: &rng)
            let cfg = env.sideToMove == .white ? spec.whiteConfig : spec.blackConfig
            let result = await selectMove(
                gameId: spec.gameId,
                position: env,
                roll: roll,
                config: cfg,
                evaluator: evaluator
            )
            if recordTrajectory {
                pending.append(PendingStep(
                    ply: env.ply,
                    side: env.sideToMove,
                    obs: env.observationTokens(roll: roll),
                    goal: env.goalTokens(solverToMove: true),
                    roll: roll,
                    result: result
                ))
            }
            do {
                try env.apply(result.bestMove, roll: roll)
            } catch {
                illegalAttempts += 1
                break
            }
            plies += 1
        }
        await withTaskCancellationShield {
            await store.finishGame(gameId: spec.gameId)
        }
        let records = finalizeTrajectory(spec: spec, pending: pending, outcome: env.outcome)
        return BackgammonBoardMatchResult(
            gameId: spec.gameId,
            variant: spec.variant,
            pliesPlayed: plies,
            outcome: env.outcome,
            illegalMovesAttempted: illegalAttempts,
            trajectory: records
        )
    }

    public func runSimultaneousMatches<E: BackgammonLeafEvaluator>(
        boards: [BackgammonBoardSpec],
        maxPliesPerGame: Int = 240,
        recordTrajectory: Bool = true,
        evaluator: E
    ) async -> BackgammonTenBoardSummary {
        var results: [BackgammonBoardMatchResult] = []
        results.reserveCapacity(boards.count)
        await withTaskGroup(of: BackgammonBoardMatchResult.self) { group in
            for spec in boards {
                group.addTask {
                    await self.playSingleBoard(
                        spec: spec,
                        maxPlies: maxPliesPerGame,
                        recordTrajectory: recordTrajectory,
                        evaluator: evaluator
                    )
                }
            }
            for await item in group {
                results.append(item)
            }
        }
        results.sort { $0.gameId < $1.gameId }
        return summarize(results)
    }

    public func runSimultaneousMatches(
        boards: [BackgammonBoardSpec],
        maxPliesPerGame: Int = 240,
        recordTrajectory: Bool = true
    ) async -> BackgammonTenBoardSummary {
        await runSimultaneousMatches(
            boards: boards,
            maxPliesPerGame: maxPliesPerGame,
            recordTrajectory: recordTrajectory,
            evaluator: BackgammonHeuristicEvaluator()
        )
    }

    private struct PendingStep {
        let ply: Int
        let side: BackgammonPlayer
        let obs: [UInt8]
        let goal: [UInt8]
        let roll: BackgammonDiceRoll
        let result: BackgammonSearchResult
    }

    private func finalizeTrajectory(
        spec: BackgammonBoardSpec,
        pending: [PendingStep],
        outcome: BackgammonOutcome
    ) -> [BackgammonTrajectoryRecord] {
        let winnerInfo: (BackgammonPlayer, Int)? = switch outcome {
        case .ongoing: nil
        case .won(let winner, _, let pts): (winner, pts)
        }
        return pending.map { step in
            let wonByMover = winnerInfo.map { $0.0 == step.side } ?? false
            let signedPoints = winnerInfo.map { $0.0 == step.side ? $0.1 : -$0.1 } ?? 0
            return BackgammonTrajectoryRecord(
                gameId: spec.gameId,
                variant: spec.variant.rawValue,
                ply: step.ply,
                sideToMove: step.side.rawValue,
                observationTokens: step.obs,
                goalTokens: step.goal,
                rollHigh: step.roll.high,
                rollLow: step.roll.low,
                chosenMoveNotation: step.result.bestMove.notation,
                steps: step.result.bestMove.steps,
                expectedEquity: step.result.expectedEquity,
                equity5Outcome: step.result.leafEstimate.asVector,
                outcomePoints: signedPoints,
                outcomeWonByMover: wonByMover
            )
        }
    }

    private func summarize(_ results: [BackgammonBoardMatchResult]) -> BackgammonTenBoardSummary {
        var whiteWins = 0
        var blackWins = 0
        var unfinished = 0
        var whitePoints = 0
        var blackPoints = 0
        var illegal = 0
        var records = 0
        for r in results {
            illegal += r.illegalMovesAttempted
            records += r.trajectory.count
            switch r.outcome {
            case .ongoing:
                unfinished += 1
            case .won(let winner, _, let pts):
                if winner == .white {
                    whiteWins += 1
                    whitePoints += pts
                } else {
                    blackWins += 1
                    blackPoints += pts
                }
            }
        }
        return BackgammonTenBoardSummary(
            results: results,
            whiteWins: whiteWins,
            blackWins: blackWins,
            unfinished: unfinished,
            whitePoints: whitePoints,
            blackPoints: blackPoints,
            totalIllegalMoves: illegal,
            totalTrajectoryRecords: records
        )
    }
}

public typealias BackgammonMultiBoardEngine = BackgammonTenBoardHarness

public enum BackgammonTrajectoryExporterError: Error, Sendable, Equatable {
    case encodingFailed(String)
    case decodingFailed(String)
}

public enum BackgammonTrajectoryExporter {
    public static func encodeJSONL(
        _ records: [BackgammonTrajectoryRecord]
    ) throws(BackgammonTrajectoryExporterError) -> Data {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        var output = Data()
        for record in records {
            do {
                let line = try encoder.encode(record)
                output.append(line)
                output.append(0x0A)
            } catch {
                throw .encodingFailed(error.localizedDescription)
            }
        }
        return output
    }

    public static func decodeJSONL(
        _ data: Data
    ) throws(BackgammonTrajectoryExporterError) -> [BackgammonTrajectoryRecord] {
        guard let text = String(data: data, encoding: .utf8) else {
            throw .decodingFailed("Invalid UTF-8 trajectory data")
        }
        let decoder = JSONDecoder()
        var records: [BackgammonTrajectoryRecord] = []
        for rawLine in text.split(whereSeparator: \.isNewline) {
            let trimmed = rawLine.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !trimmed.isEmpty, let lineData = trimmed.data(using: .utf8) else { continue }
            do {
                records.append(try decoder.decode(BackgammonTrajectoryRecord.self, from: lineData))
            } catch {
                throw .decodingFailed(error.localizedDescription)
            }
        }
        return records
    }
}

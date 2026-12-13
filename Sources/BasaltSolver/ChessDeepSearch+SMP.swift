import BasaltEnvs
import Foundation
import Synchronization

final class SMPStopSignal: Sendable {
    let flag = Synchronization::Atomic<Bool>(false)

    var isStopped: Bool {
        flag.load(ordering: .relaxed)
    }

    func stop() {
        flag.store(true, ordering: .relaxed)
    }
}

struct SearchRunControl {
    let deadline: ContinuousClock.Instant
    let stopFlag: SMPStopSignal?
    let startDepth: Int

    init(
        deadline: ContinuousClock.Instant,
        stopFlag: SMPStopSignal? = nil,
        startDepth: Int = 1
    ) {
        self.deadline = deadline
        self.stopFlag = stopFlag
        self.startDepth = startDepth
    }
}

struct ChessTTAccessor {
    var local: ChessTranspositionTable?
    let shared: SharedChessTranspositionTable?

    init(local: ChessTranspositionTable) {
        self.local = local
        self.shared = nil
    }

    init(shared: SharedChessTranspositionTable) {
        self.local = nil
        self.shared = shared
    }

    mutating func takeLocal() -> ChessTranspositionTable? {
        let out = local
        local = nil
        return out
    }

    mutating func newSearchGeneration() {
        local?.newSearchGeneration()
        shared?.newSearchGeneration()
    }

    mutating func probe(hash: UInt64, ply: Int) -> ChessTTProbeResult? {
        if let shared {
            return shared.probe(hash: hash, ply: ply)
        }
        return local?.probe(hash: hash, ply: ply)
    }

    mutating func store(
        hash: UInt64,
        depth: Int,
        score: Int32,
        bound: ChessTTBound,
        bestAction: Int32,
        ply: Int
    ) {
        if let shared {
            shared.store(hash: hash, depth: depth, score: score, bound: bound, bestAction: bestAction, ply: ply)
        } else {
            local?.store(hash: hash, depth: depth, score: score, bound: bound, bestAction: bestAction, ply: ply)
        }
    }
}

private struct SMPWorkerConfig: Sendable {
    let workerId: Int
    let position: Chess
    let deadline: ContinuousClock.Instant
    let sharedTable: SharedChessTranspositionTable
    let historyHashes: [UInt64]
    let rootPriors: [Int: Float]
    let config: ChessDeepSearchConfig
    let stopFlag: SMPStopSignal
}

extension ChessDeepSearch {
    public static func searchParallel(
        position: Chess,
        deadline: ContinuousClock.Instant,
        sharedTable: SharedChessTranspositionTable,
        historyHashes: [UInt64] = [],
        rootPriors: [Int: Float] = [:],
        config: ChessDeepSearchConfig = ChessDeepSearchConfig()
    ) async -> ChessDeepSearchResult {
        let workers = max(1, min(12, config.threads))
        sharedTable.newSearchGeneration()
        if workers == 1 {
            var accessor = ChessTTAccessor(shared: sharedTable)
            return runContext(
                position: position, accessor: &accessor,
                historyHashes: historyHashes, rootPriors: rootPriors,
                config: config, control: SearchRunControl(deadline: deadline)
            )
        }
        let stopFlag = SMPStopSignal()
        let start = ContinuousClock.now
        let outcomes = await withTaskCancellationHandler {
            await withTaskGroup(of: (Int, ChessDeepSearchResult).self) { group in
                for workerId in 0 ..< workers {
                    var workerCfg = config
                    if workerId > 0 {
                        workerCfg.aspirationWindowCp = config.aspirationWindowCp + Int32((workerId % 4) * 10)
                    }
                    let payload = SMPWorkerConfig(
                        workerId: workerId,
                        position: position,
                        deadline: deadline,
                        sharedTable: sharedTable,
                        historyHashes: historyHashes,
                        rootPriors: rootPriors,
                        config: workerCfg,
                        stopFlag: stopFlag
                    )
                    group.addTask {
                        await runSMPWorker(payload)
                    }
                }
                var collected: [(Int, ChessDeepSearchResult)] = []
                collected.reserveCapacity(workers)
                for await item in group {
                    collected.append(item)
                }
                return collected
            }
        } onCancel: {
            stopFlag.stop()
        }
        return selectBestSMPResult(outcomes: outcomes, start: start)
    }

    @concurrent
    private static func runSMPWorker(_ payload: SMPWorkerConfig) async -> (Int, ChessDeepSearchResult) {
        defer {
            if payload.workerId == 0 {
                payload.stopFlag.stop()
            }
        }
        var accessor = ChessTTAccessor(shared: payload.sharedTable)
        let startDepth = payload.workerId == 0 ? 1 : (1 + (payload.workerId % 2))
        let control = SearchRunControl(
            deadline: payload.deadline,
            stopFlag: payload.stopFlag,
            startDepth: startDepth
        )
        let res = runContext(
            position: payload.position,
            accessor: &accessor,
            historyHashes: payload.historyHashes,
            rootPriors: payload.rootPriors,
            config: payload.config,
            control: control
        )
        return (payload.workerId, res)
    }

    private static func selectBestSMPResult(
        outcomes: [(Int, ChessDeepSearchResult)],
        start: ContinuousClock.Instant
    ) -> ChessDeepSearchResult {
        let totalNodes = outcomes.reduce(0) { $0 + $1.1.nodesVisited }
        let totalHits = outcomes.reduce(0) { $0 + $1.1.ttHits }
        let primary = outcomes.first(where: { $0.0 == 0 })?.1 ?? outcomes[0].1
        var chosen = primary
        for (_, res) in outcomes where !res.bestUCI.isEmpty {
            if res.scoreCentipawns >= ChessTranspositionTable.mateThreshold && res.scoreCentipawns > chosen.scoreCentipawns {
                chosen = res
            } else if res.completedDepth > chosen.completedDepth && chosen.scoreCentipawns < ChessTranspositionTable.mateThreshold {
                chosen = res
            }
        }
        let elapsed = start.duration(to: .now)
        let ms = Double(elapsed.components.seconds) * 1000.0
            + Double(elapsed.components.attoseconds) / 1_000_000_000_000_000.0
        return ChessDeepSearchResult(
            bestAction: chosen.bestAction,
            bestUCI: chosen.bestUCI,
            scoreCentipawns: chosen.scoreCentipawns,
            completedDepth: chosen.completedDepth,
            nodesVisited: totalNodes,
            ttHits: totalHits,
            timedOut: chosen.timedOut,
            elapsedMilliseconds: ms
        )
    }
}

extension DeepSearchContext {
    func pickNextMove(
        at start: Int,
        moves: inout ChessSearchMoves,
        scores: inout InlineArray<256, Int32>
    ) {
        var bestIdx = start
        var bestVal = scores[start]
        var idx = start + 1
        while idx < moves.count {
            if scores[idx] > bestVal {
                bestVal = scores[idx]
                bestIdx = idx
            }
            idx += 1
        }
        if bestIdx != start {
            moves.swapAt(start, bestIdx)
            let tmp = scores[start]
            scores[start] = scores[bestIdx]
            scores[bestIdx] = tmp
        }
    }

    mutating func recordQuietCutoff(move: ChessMove, whiteToMove: Bool, ply: Int, depth: Int) {
        let packed = UInt16(move.from) << 6 | UInt16(move.to)
        if ply < 72 && killersPrimary[ply] != packed {
            killersSecondary[ply] = killersPrimary[ply]
            killersPrimary[ply] = packed
        }
        let sideBase = whiteToMove ? 0 : 4096
        let bonus = Int32(min(400, depth * depth))
        let idx = sideBase + Int(packed)
        historyScores[idx] = min(200_000, historyScores[idx] + bonus)
    }

    func isEndgameStalemate(_ position: Chess) -> Bool {
        position.isZugzwangProne && !position.hasAnyLegalMove
    }

    func isRepetition(hash: UInt64, ply: Int) -> Bool {
        if historySet.contains(hash) { return true }
        var idx = ply - 2
        while idx >= 0 {
            if pathHashes[idx] == hash { return true }
            idx -= 2
        }
        return false
    }

    func ttCutoffScore(hit: ChessTTProbeResult, window: SearchWindow) -> Int32? {
        switch hit.bound {
        case .exact: return hit.score
        case .lower: return hit.score >= window.beta ? hit.score : nil
        case .upper: return hit.score <= window.alpha ? hit.score : nil
        case .none: return nil
        }
    }

    mutating func checkBudget() {
        nodesVisited += 1
        if config.maxNodes > 0 && nodesVisited >= config.maxNodes && currentIterDepth > startDepth {
            timedOut = true
            return
        }
        if (nodesVisited & 1023) == 0 && currentIterDepth > startDepth {
            if stopFlag?.isStopped == true || Task.isCancelled || ContinuousClock.now >= deadline {
                timedOut = true
            }
        }
    }
}

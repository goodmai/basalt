import BasaltCore
import BasaltEnvs
import BasaltSolver
import Foundation

public struct SolverChessRESTBridge: SolverChessServiceProvider {
    public typealias RegistryDiscoverer = @Sendable () -> [UCIChessEngineDescriptor]
    public typealias EngineFactory = @Sendable (_ spec: String, _ config: ExternalUCIChessConfig) throws -> ExternalUCIChessEngine

    private let discoverer: RegistryDiscoverer
    private let engineFactory: EngineFactory

    public init(
        discoverer: @escaping RegistryDiscoverer = { UCIChessEngineRegistry.discover() },
        engineFactory: EngineFactory? = nil
    ) {
        self.discoverer = discoverer
        self.engineFactory = engineFactory ?? { spec, config in
            try Self.defaultCreateEngine(spec: spec, config: config, discoverer: discoverer)
        }
    }

    public func listEngines() async throws -> [SolverUCIEngineInfo] {
        discoverer().map { item in
            SolverUCIEngineInfo(
                family: item.family.rawValue,
                binaryName: item.binaryName,
                executablePath: item.executablePath,
                defaultArguments: item.defaultArguments
            )
        }
    }

    public func analyze(_ request: SolverChessAnalyzeRequest) async throws -> SolverChessAnalyzeResponse {
        try request.validate()
        let position = try Self.resolvePosition(fen: request.fen, movesUCI: request.movesUCI, isChess960: request.chess960)
        let engineSpec = try resolveEngineSpec(requested: request.engine)
        let limits = Self.searchLimits(depth: request.depth, movetimeMs: request.movetimeMs)
        let config = ExternalUCIChessConfig(
            engineName: engineSpec,
            isChess960: request.chess960,
            multiPV: request.multiPV,
            defaultLimits: limits
        )
        let engine = try engineFactory(engineSpec, config)
        defer {
            await withTaskCancellationShield {
                await engine.close()
            }
        }
        let identity = try await engine.start()
        let best = try await engine.analyze(position: position, limits: limits)
        let lines = Self.mapAnalyzeLines(best: best, maxMultiPV: request.multiPV)
        return SolverChessAnalyzeResponse(
            fen: position.fen,
            engineName: identity.name,
            bestMove: best.bestMove,
            ponderMove: best.ponderMove,
            lines: lines,
            isChess960: request.chess960
        )
    }

    public func runGauntlet(_ request: SolverChessGauntletRequest) async throws -> SolverChessGauntletResponse {
        try request.validate()
        var matchConfig = ChessArenaMatchConfig(
            engineAName: request.engineA,
            engineBName: request.engineB,
            maxBoards: request.boards,
            sprt: SPRTConfig(elo0: request.elo0, elo1: request.elo1),
            isChess960: request.chess960
        )
        matchConfig.stopOnSPRTDecision = true
        let resolved = try resolveMatchSelectors(request: request)
        defer {
            await withTaskCancellationShield {
                for engine in resolved.closable {
                    await engine.close()
                }
            }
        }
        let openings = ChessArenaOpeningSeed.defaultOpenings(count: request.pairs, isChess960: request.chess960)
        let report = try await ChessSPRTArena.runMatch(
            engineA: resolved.selectorA,
            engineB: resolved.selectorB,
            openings: openings,
            config: matchConfig
        )
        let s = report.scoreboard
        return SolverChessGauntletResponse(
            engineA: request.engineA,
            engineB: request.engineB,
            winsA: s.winsA,
            draws: s.draws,
            lossesA: s.lossesA,
            sprtStatus: report.sprt.status.rawValue
        ).withMetrics(
            eloDelta: report.sprt.eloDelta,
            llr: report.sprt.llr,
            stoppedEarly: report.stoppedEarly
        )
    }
}

private extension SolverChessRESTBridge {
    func resolveEngineSpec(requested: String?) throws(BasaltError) -> String {
        if let requested {
            let trimmed = requested.trimmingCharacters(in: .whitespacesAndNewlines)
            if !trimmed.isEmpty { return trimmed }
        }
        guard let first = discoverer().first else {
            throw .inferenceHardwareFailure(reason: "No UCI chess engine available on host")
        }
        return first.executablePath
    }

    func resolveMatchSelectors(
        request: SolverChessGauntletRequest
    ) throws -> (selectorA: any LichessMoveSelector, selectorB: any LichessMoveSelector, closable: [ExternalUCIChessEngine]) {
        var closable: [ExternalUCIChessEngine] = []
        let limit = UCIChessSearchLimits(moveTimeMs: request.movetimeMs)
        let selectorA: any LichessMoveSelector
        if request.engineA.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() == "basalt" {
            selectorA = LichessDeepChessSelector(fixedMoveBudgetMs: request.movetimeMs)
        } else {
            let cfgA = ExternalUCIChessConfig(engineName: request.engineA, isChess960: request.chess960, defaultLimits: limit)
            let engA = try engineFactory(request.engineA, cfgA)
            closable.append(engA)
            selectorA = engA
        }
        let selectorB: any LichessMoveSelector
        if request.engineB.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() == "basalt" {
            selectorB = LichessDeepChessSelector(fixedMoveBudgetMs: request.movetimeMs)
        } else {
            let cfgB = ExternalUCIChessConfig(engineName: request.engineB, isChess960: request.chess960, defaultLimits: limit)
            let engB = try engineFactory(request.engineB, cfgB)
            closable.append(engB)
            selectorB = engB
        }
        return (selectorA, selectorB, closable)
    }

    static func defaultCreateEngine(
        spec: String,
        config: ExternalUCIChessConfig,
        discoverer: RegistryDiscoverer
    ) throws(BasaltError) -> ExternalUCIChessEngine {
        let trimmed = spec.trimmingCharacters(in: .whitespacesAndNewlines)
        let lower = trimmed.lowercased()
        if let family = UCIChessEngineFamily(rawValue: lower), family != .custom {
            guard let found = discoverer().first(where: { $0.family == family }) else {
                throw .invalidRequestStructure(details: "No '\(trimmed)' UCI binary discovered on host")
            }
            return ExternalUCIChessEngine(
                executablePath: found.executablePath,
                arguments: found.defaultArguments,
                config: config
            )
        }
        do {
            let verified = try UCIChessSandboxPolicy().validateExecutable(at: trimmed)
            return ExternalUCIChessEngine(executablePath: verified, config: config)
        } catch {
            throw .invalidRequestStructure(details: "\(error)")
        }
    }

    static func resolvePosition(
        fen: String,
        movesUCI: [String],
        isChess960: Bool
    ) throws(BasaltError) -> Chess {
        let trimmed = fen.trimmingCharacters(in: .whitespacesAndNewlines)
        var position: Chess
        if trimmed.lowercased() == "startpos" {
            position = Chess()
        } else {
            do {
                position = try Chess(fen: trimmed, isChess960: isChess960)
            } catch {
                throw .invalidRequestStructure(details: "Invalid chess FEN '\(trimmed)': \(error)")
            }
        }
        for uci in movesUCI {
            do {
                let action = try position.action(uci: Substring(uci))
                _ = try position.step(action)
            } catch {
                throw .invalidRequestStructure(details: "Illegal UCI move '\(uci)' for position '\(position.fen)'")
            }
        }
        return position
    }

    static func searchLimits(depth: Int?, movetimeMs: Int?) -> UCIChessSearchLimits {
        if let movetimeMs {
            return UCIChessSearchLimits(moveTimeMs: movetimeMs, depth: depth)
        }
        if let depth {
            return UCIChessSearchLimits(depth: depth)
        }
        return UCIChessSearchLimits(moveTimeMs: 50)
    }

    static func mapAnalyzeLines(best: UCIChessBestMove, maxMultiPV: Int) -> [SolverChessAnalyzeLine] {
        let sorted = best.multiPVLines
            .filter { $0.key >= 1 && $0.key <= maxMultiPV }
            .sorted { $0.key < $1.key }
            .map(\.value)
        let sourceLines: [UCIChessInfoLine]
        if !sorted.isEmpty {
            sourceLines = sorted
        } else if let primary = best.primaryInfo {
            sourceLines = [primary]
        } else {
            sourceLines = []
        }
        return sourceLines.enumerated().map { idx, info in
            let pvIdx = max(1, min(maxMultiPV, info.multiPV > 0 ? info.multiPV : (idx + 1)))
            var scoreCp: Int?
            var mateIn: Int?
            switch info.score {
            case .cp(let cp): scoreCp = cp
            case .mate(let m): mateIn = m
            case nil: break
            }
            return SolverChessAnalyzeLine(
                multiPV: pvIdx,
                depth: max(0, info.depth ?? 0),
                scoreCp: scoreCp,
                mateIn: mateIn,
                nodes: info.nodes,
                pv: info.pv
            )
        }
    }
}

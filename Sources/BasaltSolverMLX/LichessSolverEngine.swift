import BasaltCore
import BasaltEnvs
import BasaltSolver
import Foundation
import MLX

private actor NeuralRootPriorActor {
    private let actor: SolverLatentActor
    private let depthConfig: DepthRegulatorConfig
    private var lastVariantIs960: Bool?

    init(actor: SolverLatentActor, depthConfig: DepthRegulatorConfig) {
        self.actor = actor
        self.depthConfig = depthConfig
    }

    func rootPriors(
        position: Chess,
        deadline: ContinuousClock.Instant
    ) async -> [Int: Float] {
        guard ContinuousClock.now < deadline else { return [:] }
        let env = UnifiedBoardEnv(chess: position)
        if lastVariantIs960 != position.isChess960 {
            await actor.resetGoal(goalTokens: env.goalTokens(solverToMove: true))
            lastVariantIs960 = position.isChess960
        }
        var budget = SolverResourceBudget(
            maxSteps: 1,
            totalFlops: 100_000,
            flopsBase: 10,
            flopsPerSim: 10,
            maxDepthBin: 0
        )
        var opts = SearchStepOptions(temperature: 0, moveDeadline: deadline, evalDiagnostics: true)
        opts.searchAlgorithm = .auto
        guard let summary = try? await actor.searchMove(
            state: env,
            motivation: MotivationOutput.neutral,
            depthConfig: depthConfig,
            budget: &budget,
            options: opts
        ) else {
            return [:]
        }
        var mapped: [Int: Float] = [:]
        for (canonicalAction, prob) in summary.priors where prob > 0.001 {
            if let chessAction = LichessPositionReconstructor.canonicalToChessAction(
                position: position, canonicalAction: canonicalAction
            ) {
                mapped[chessAction] = prob
            }
        }
        return mapped
    }

    func releaseResources() async {
        await actor.releaseResources()
    }
}

public struct LichessSolverMoveSelector: LichessMoveSelector {
    private let priorProvider: NeuralRootPriorActor
    private let tableStore: ChessGameTableStore
    private let searchConfig: ChessDeepSearchConfig
    private let modelId: String
    private let maxDepthBinCap: Int

    public init(
        actor: SolverLatentActor,
        depthConfig: DepthRegulatorConfig = DepthRegulatorConfig(),
        modelId: String = "goodmai/basalt-ts-v3-solver",
        maxDepthBinCap: Int = 3,
        tableStore: ChessGameTableStore = ChessGameTableStore(),
        searchConfig: ChessDeepSearchConfig = ChessDeepSearchConfig()
    ) {
        self.priorProvider = NeuralRootPriorActor(actor: actor, depthConfig: depthConfig)
        self.tableStore = tableStore
        self.searchConfig = searchConfig
        self.modelId = modelId
        self.maxDepthBinCap = max(0, min(5, maxDepthBinCap))
    }

    public static func resolveCheckpointDirectory(modelSpec: String) async throws -> URL {
        let expanded = (modelSpec as NSString).expandingTildeInPath
        let localURL = URL(fileURLWithPath: expanded)
        if FileManager.default.fileExists(atPath: localURL.appending(path: "config.json").path) {
            return localURL
        }
        return try await SolverCheckpointLoader.downloadCheckpoint(repoId: modelSpec)
    }

    public static func load(
        modelSpec: String = "goodmai/basalt-ts-v3-solver",
        maxDepthBinCap: Int = 3
    ) async throws -> LichessSolverMoveSelector {
        let dir = try await resolveCheckpointDirectory(modelSpec: modelSpec)
        let (actor, _, depthCfg) = try SolverCheckpointLoader.loadActor(from: dir)
        return LichessSolverMoveSelector(
            actor: actor,
            depthConfig: depthCfg,
            modelId: modelSpec,
            maxDepthBinCap: maxDepthBinCap
        )
    }

    public func releaseResources() async {
        await priorProvider.releaseResources()
        await tableStore.evictAll()
    }

    public func finishGame(gameId: String) async {
        await tableStore.evict(gameId: gameId)
    }

    @concurrent
    public func selectMove(for request: LichessMoveRequest) async throws -> LichessMoveChoice {
        let start = ContinuousClock.now
        let pos = request.position
        guard !pos.legalMask.isEmpty else {
            throw LichessBotError.invalidPosition("No legal moves in position \(pos.fen)")
        }
        let seed = LichessDeepChessSelector.bookSeed(gameId: request.gameId, base: 0x9E37_79B9_7F4A_7C15)
        if let book = ChessOpeningBook.lookup(position: pos, ply: request.ply, seed: seed) {
            return LichessMoveChoice(
                uci: book.uci,
                elapsedMs: LichessDeepChessSelector.elapsedMilliseconds(since: start),
                searchScoreCp: 0,
                depthBin: 0,
                usedPreSearchOverride: false
            )
        }
        let allocation = allocateTime(request: request)
        let targetMs = max(15, min(allocation.hardMilliseconds, allocation.softMilliseconds))
        let searchDeadline = start.advanced(by: .milliseconds(targetMs))
        var priors: [Int: Float] = [:]
        if request.activeGameCount <= 2 && allocation.hardMilliseconds >= 450 {
            let priorDeadline = start.advanced(by: .milliseconds(min(120, targetMs / 4)))
            priors = await priorProvider.rootPriors(position: pos, deadline: priorDeadline)
        }
        let checkedOut = await tableStore.checkout(gameId: request.gameId)
        var table = checkedOut.table
        let result = ChessDeepSearch.search(
            position: pos,
            deadline: searchDeadline,
            table: &table,
            historyHashes: request.positionHistoryHashes,
            rootPriors: priors,
            config: searchConfig
        )
        await withTaskCancellationShield {
            await tableStore.checkin(gameId: request.gameId, token: checkedOut.token, table: table)
        }
        guard let uci = resolvedLegalUCI(result: result, position: pos) else {
            throw LichessBotError.invalidPosition("Unable to map legal UCI move for \(pos.fen)")
        }
        return LichessMoveChoice(
            uci: uci,
            elapsedMs: LichessDeepChessSelector.elapsedMilliseconds(since: start),
            searchScoreCp: Float(result.scoreCentipawns),
            depthBin: result.completedDepth,
            usedPreSearchOverride: false
        )
    }

    private func allocateTime(request: LichessMoveRequest) -> RapidMoveAllocation {
        let cap = min(maxDepthBinCap, 3)
        let budget = SolverResourceBudget(
            maxSteps: 1,
            totalFlops: 500_000,
            flopsBase: 10,
            flopsPerSim: 10,
            maxDepthBin: cap
        )
        return LichessClockBridge.allocateMove(
            state: request.state,
            clockConfig: request.clockConfig,
            botIsWhite: request.botIsWhite,
            ply: request.ply,
            budget: budget,
            activeGameCount: request.activeGameCount
        )
    }

    private func resolvedLegalUCI(result: ChessDeepSearchResult, position: Chess) -> String? {
        if !result.bestUCI.isEmpty { return result.bestUCI }
        return LichessPositionReconstructor.legalUCI(position: position, chessAction: result.bestAction)
            ?? position.legalMovesUCI.first?.uci
    }
}

import BasaltCore
import BasaltEnvs
import BasaltSolver
import Foundation
import MLX

private actor NeuralRootPriorActor {
    private var standardActor: SolverLatentActor?
    private var chess960Actor: SolverLatentActor?
    private let checkpointDirectory: URL?
    private let depthConfig: DepthRegulatorConfig
    private var standardGoalIs960: Bool?
    private var chess960GoalInitialized: Bool = false
    private var attemptedChess960Load: Bool = false
    private var releaseEpoch: UInt64 = 0
    private let standardAdapterName: String?
    private var chess960AdapterName: String?

    init(
        actor: SolverLatentActor,
        depthConfig: DepthRegulatorConfig,
        checkpointDirectory: URL? = nil,
        standardAdapterName: String? = nil
    ) {
        self.standardActor = actor
        self.depthConfig = depthConfig
        self.checkpointDirectory = checkpointDirectory
        self.standardAdapterName = standardAdapterName
    }

    func loadedAdapters() -> (standard: String?, chess960: String?) {
        (standardAdapterName, chess960AdapterName)
    }

    func rootPriors(
        position: Chess,
        deadline: ContinuousClock.Instant
    ) async -> [Int: Float] {
        guard ContinuousClock.now < deadline else { return [:] }
        guard let resolved = resolveActor(isChess960: position.isChess960) else { return [:] }
        guard ContinuousClock.now < deadline else { return [:] }
        let env = UnifiedBoardEnv(chess: position)
        await ensureGoalInitialized(actor: resolved.actor, dedicated960: resolved.dedicated960, env: env, is960: position.isChess960)
        var budget = SolverResourceBudget(
            maxSteps: 1,
            totalFlops: 100_000,
            flopsBase: 10,
            flopsPerSim: 10,
            maxDepthBin: 0
        )
        var opts = SearchStepOptions(temperature: 0, moveDeadline: deadline, evalDiagnostics: true)
        opts.searchAlgorithm = .auto
        guard let summary = try? await resolved.actor.searchMove(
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
        releaseEpoch &+= 1
        let std = standardActor
        let fischer = chess960Actor
        standardActor = nil
        chess960Actor = nil
        standardGoalIs960 = nil
        chess960GoalInitialized = false
        chess960AdapterName = nil
        await withTaskCancellationShield {
            if let std { await std.releaseResources() }
            if let fischer { await fischer.releaseResources() }
        }
    }

    private func resolveActor(isChess960: Bool) -> (actor: SolverLatentActor, dedicated960: Bool)? {
        if isChess960 {
            if let existing = chess960Actor {
                return (existing, true)
            }
            if !attemptedChess960Load, let dir = checkpointDirectory {
                attemptedChess960Load = true
                if let (loaded, _, _) = try? SolverCheckpointLoader.loadActor(from: dir, domainAdapter: "chess960") {
                    chess960Actor = loaded
                    chess960AdapterName = "chess960"
                    return (loaded, true)
                }
            }
        }
        guard let standardActor else { return nil }
        return (standardActor, false)
    }

    private func ensureGoalInitialized(
        actor: SolverLatentActor,
        dedicated960: Bool,
        env: UnifiedBoardEnv,
        is960: Bool
    ) async {
        let startEpoch = releaseEpoch
        if dedicated960 {
            guard !chess960GoalInitialized else { return }
            await actor.resetGoal(goalTokens: env.goalTokens(solverToMove: true))
            if releaseEpoch == startEpoch { chess960GoalInitialized = true }
        } else if standardGoalIs960 != is960 {
            await actor.resetGoal(goalTokens: env.goalTokens(solverToMove: true))
            if releaseEpoch == startEpoch { standardGoalIs960 = is960 }
        }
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

    private init(
        priorProvider: NeuralRootPriorActor,
        modelId: String,
        maxDepthBinCap: Int,
        tableStore: ChessGameTableStore,
        searchConfig: ChessDeepSearchConfig
    ) {
        self.priorProvider = priorProvider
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
        return try await SolverCheckpointLoader.downloadCheckpoint(repoId: modelSpec, domainAdapter: "chess")
    }

    public static func load(
        modelSpec: String = "goodmai/basalt-ts-v3-solver",
        maxDepthBinCap: Int = 3,
        nnuePath: String? = nil
    ) async throws -> LichessSolverMoveSelector {
        let dir = try await resolveCheckpointDirectory(modelSpec: modelSpec)
        let adapterConfig = try SolverCheckpointLoader.availableDomainAdapters(in: dir)
        let standardAdapter = resolveAvailableAdapterName(requested: "chess", in: dir, config: adapterConfig)
        let lazy960Dir = hasDistinctChess960Adapter(in: dir, config: adapterConfig) ? dir : nil
        let (actor, _, depthCfg) = try SolverCheckpointLoader.loadActor(from: dir, domainAdapter: "chess")
        let provider = NeuralRootPriorActor(
            actor: actor,
            depthConfig: depthCfg,
            checkpointDirectory: lazy960Dir,
            standardAdapterName: standardAdapter
        )
        var loadedNNUE: TrainedChessNNUE?
        if let nnueURL = resolveNNUEURL(explicitPath: nnuePath, checkpointDirectory: dir) {
            do {
                loadedNNUE = try TrainedChessNNUE.load(from: nnueURL)
                print("Loaded TS-21 HalfKAv2-256x2+FullThreats-32x2 NNUE from \(nnueURL.path)")
            } catch {
                print("Warning: failed to load NNUE at \(nnueURL.path): \(error); using built-in heuristic")
            }
        }
        return LichessSolverMoveSelector(
            priorProvider: provider,
            modelId: modelSpec,
            maxDepthBinCap: maxDepthBinCap,
            tableStore: ChessGameTableStore(),
            searchConfig: ChessDeepSearchConfig(nnue: loadedNNUE)
        )
    }

    public func loadedDomainAdapters() async -> (standard: String?, chess960: String?) {
        await priorProvider.loadedAdapters()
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
}

extension LichessSolverMoveSelector {
    public static func resolveNNUEURL(
        explicitPath: String? = nil,
        checkpointDirectory: URL
    ) -> URL? {
        if let explicitPath {
            let trimmed = explicitPath.trimmingCharacters(in: .whitespacesAndNewlines)
            if !trimmed.isEmpty {
                let expanded = (trimmed as NSString).expandingTildeInPath
                let candidate = URL(fileURLWithPath: expanded)
                if FileManager.default.fileExists(atPath: candidate.path) {
                    return candidate
                }
            }
        }
        let homeCache = FileManager.default.homeDirectoryForCurrentUser
            .appending(path: ".cache/basalt/ts21/chess_nnue.safetensors")
        let candidates = [
            checkpointDirectory.appending(path: "chess_nnue.safetensors"),
            checkpointDirectory.appending(path: "runs/v21_ts21_nnue_dora/chess_nnue.safetensors"),
            homeCache,
        ]
        return candidates.first { FileManager.default.fileExists(atPath: $0.path) }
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

    private static func resolveAvailableAdapterName(
        requested: String,
        in directory: URL,
        config: SolverDomainAdaptersConfig?
    ) -> String? {
        guard let config, config.supportsAdapter(requested) else { return nil }
        let resolved = config.resolvedAdapterName(for: requested)
        guard !config.isIdentityBypassed(resolved),
              SolverDomainAdapterMerger.resolveAdapterFile(in: directory, adapterName: resolved) != nil else {
            return nil
        }
        return resolved
    }

    private static func hasDistinctChess960Adapter(
        in directory: URL,
        config: SolverDomainAdaptersConfig?
    ) -> Bool {
        guard let config,
              let fischerName = resolveAvailableAdapterName(requested: "chess960", in: directory, config: config) else {
            return false
        }
        let stdName = resolveAvailableAdapterName(requested: "chess", in: directory, config: config)
        return stdName != fischerName
    }
}

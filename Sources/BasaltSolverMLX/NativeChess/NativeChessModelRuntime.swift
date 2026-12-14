import BasaltEnvs
import BasaltSolver
import Foundation
import MLX

public struct NativeChessModelOptions: Sendable, Codable, Equatable {
    public var family: NativeChessModelFamily?
    public var selfElo: Int
    public var opponentElo: Int
    public var temperature: Float
    public var seed: UInt64?
    public var searchDepth: Int
    public var threads: Int = 1

    public init(
        family: NativeChessModelFamily? = nil,
        selfElo: Int = 1500,
        opponentElo: Int = 1500,
        temperature: Float = 0,
        seed: UInt64? = nil,
        searchDepth: Int = 0
    ) {
        self.family = family
        self.selfElo = selfElo
        self.opponentElo = opponentElo
        self.temperature = max(0, temperature)
        self.seed = seed
        self.searchDepth = max(0, min(24, searchDepth))
    }
}

public struct NativeChessModelDescriptor: Sendable, Codable, Equatable {
    public let path: String
    public let family: NativeChessModelFamily
    public let backend: String
    public let parameterSummary: String
}

enum LoadedNativeChessBackend {
    case nnue(NativeChessNNUEEvaluator)
    case lc0(Lc0MLXNetwork)
    case maia2(Maia2MLXNetwork)
    case searchless(SearchlessChessMLXNetwork)
}

public actor NativeChessModelActor {
    private let path: String
    private let options: NativeChessModelOptions
    private let family: NativeChessModelFamily
    private var backend: LoadedNativeChessBackend?
    private var games: [String: ChessTranspositionTable] = [:]

    private init(
        path: String,
        family: NativeChessModelFamily,
        options: NativeChessModelOptions,
        backend: LoadedNativeChessBackend
    ) {
        self.path = path
        self.family = family
        self.options = options
        self.backend = backend
    }

    public static func load(
        from url: URL,
        options: NativeChessModelOptions = NativeChessModelOptions()
    ) throws -> NativeChessModelActor {
        guard FileManager.default.fileExists(atPath: url.path) else {
            throw NativeChessModelError.fileNotFound(url.path)
        }
        let family = try options.family ?? NativeChessFormatDetector.detect(at: url)
        let loaded: LoadedNativeChessBackend
        switch family {
        case .stockfishNNUE, .berserkNN, .koivistoNet, .cloverNNUE:
            loaded = .nnue(try NativeChessNNUEEvaluator.load(from: url, family: family))
        case .lc0Protobuf, .maia:
            loaded = .lc0(try Lc0MLXNetwork(url: url, family: family))
        case .maia2:
            loaded = .maia2(try Maia2MLXNetwork(url: url))
        case .searchlessChess:
            loaded = .searchless(try SearchlessChessMLXNetwork(url: url))
        }
        return NativeChessModelActor(path: url.path, family: family, options: options, backend: loaded)
    }

    public func describe() -> NativeChessModelDescriptor {
        switch backend {
        case .nnue:
            NativeChessModelDescriptor(path: path, family: family, backend: "swift-simd", parameterSummary: "in-process INT16/INT8 NNUE")
        case .lc0(let net):
            NativeChessModelDescriptor(
                path: path,
                family: family,
                backend: "mlx-gpu",
                parameterSummary: "channels=\(net.decoded.residualChannels) blocks=\(net.decoded.residual.count) enc=\(net.decoded.encoder.count)"
            )
        case .maia2(let net):
            NativeChessModelDescriptor(
                path: path,
                family: family,
                backend: "mlx-gpu",
                parameterSummary: "dModel=\(net.config.dModel) layers=\(net.config.numLayers) eloBuckets=\(net.config.eloBuckets)"
            )
        case .searchless(let net):
            NativeChessModelDescriptor(
                path: path,
                family: family,
                backend: "mlx-gpu",
                parameterSummary: "dModel=\(net.config.dModel) layers=\(net.config.numLayers) buckets=\(net.config.returnBuckets)"
            )
        case .none:
            NativeChessModelDescriptor(path: path, family: family, backend: "released", parameterSummary: "unloaded")
        }
    }

    public func evaluate(position: Chess, history: [Chess] = []) throws -> NativeChessEvaluation {
        guard let backend else { throw NativeChessModelError.invalidHeader("Native chess model already released") }
        switch backend {
        case .nnue(let evaluator):
            return try evaluateNNUE(evaluator, position: position)
        case .lc0(let net):
            let sampling = MaiaSamplingConfig(
                temperature: options.temperature,
                eloTag: family == .maia ? options.selfElo : nil,
                seed: options.seed
            )
            return try net.evaluate(position: position, history: history, sampling: sampling)
        case .maia2(let net):
            return try net.evaluate(position: position, selfElo: options.selfElo, oppElo: options.opponentElo)
        case .searchless(let net):
            return try net.evaluate(position: position)
        }
    }

    public func selectMove(
        position: Chess,
        history: [Chess] = [],
        historyHashes: [UInt64] = [],
        movetimeMs: Int = 50,
        gameId: String = "cli"
    ) throws -> LichessMoveChoice {
        let start = ContinuousClock.now
        guard let backend else { throw NativeChessModelError.invalidHeader("Native chess model already released") }
        switch backend {
        case .nnue(let evaluator):
            return try selectWithNNUE(
                evaluator, position: position, historyHashes: historyHashes,
                movetimeMs: movetimeMs, gameId: gameId, start: start
            )
        case .lc0, .maia2, .searchless:
            return try selectWithMLX(
                position: position, history: history, historyHashes: historyHashes,
                movetimeMs: movetimeMs, gameId: gameId, start: start
            )
        }
    }

    public func finishGame(gameId: String) {
        games.removeValue(forKey: gameId)
    }

    public func releaseResources() {
        backend = nil
        games.removeAll()
        Memory.clearCache()
    }
}

extension NativeChessModelActor {
    private func evaluateNNUE(
        _ evaluator: NativeChessNNUEEvaluator,
        position: Chess
    ) throws -> NativeChessEvaluation {
        let legal = position.legalMovesUCI
        guard !legal.isEmpty else { throw NativeChessModelError.noLegalMoves }
        var scored: [(action: Int, uci: String, logit: Float)] = []
        scored.reserveCapacity(legal.count)
        var bestScore: Int32 = Int32.min
        var bestUCI = legal[0].uci
        for item in legal {
            var child = position
            _ = try child.step(item.action)
            let score = -evaluator.evaluateCentipawns(position: child)
            if score > bestScore {
                bestScore = score
                bestUCI = item.uci
            }
            scored.append((item.action, item.uci, Float(score) / 100.0))
        }
        let chosen = try Lc0BoardEncoder.softmaxPolicyAndBest(logits: scored, temperature: max(0.5, options.temperature), seed: nil)
        let rootCp = evaluator.evaluateCentipawns(position: position)
        return NativeChessEvaluation(
            family: family,
            scoreCentipawns: rootCp,
            wdl: nil,
            policyByAction: chosen.policyByAction,
            bestUCI: bestUCI,
            evaluatedNodes: legal.count + 1
        )
    }

    private func selectWithNNUE(
        _ evaluator: NativeChessNNUEEvaluator,
        position: Chess,
        historyHashes: [UInt64],
        movetimeMs: Int,
        gameId: String,
        start: ContinuousClock.Instant
    ) throws -> LichessMoveChoice {
        var table = games.removeValue(forKey: gameId) ?? ChessTranspositionTable(sizePowerOfTwo: 14)
        let depth = options.searchDepth > 0 ? options.searchDepth : 16
        let cfg = ChessDeepSearchConfig(maxDepth: depth, nativeNNUE: evaluator, threads: options.threads)
        let deadline = ContinuousClock.now.advanced(by: .milliseconds(max(5, movetimeMs)))
        let res = ChessDeepSearch.search(
            position: position,
            deadline: deadline,
            table: &table,
            historyHashes: historyHashes,
            config: cfg
        )
        games[gameId] = table
        return try buildMoveChoice(
            action: res.bestAction, uci: res.bestUCI, position: position,
            cp: Float(res.scoreCentipawns), depth: res.completedDepth, start: start
        )
    }

    private func selectWithMLX(
        position: Chess,
        history: [Chess],
        historyHashes: [UInt64],
        movetimeMs: Int,
        gameId: String,
        start: ContinuousClock.Instant
    ) throws -> LichessMoveChoice {
        let evalRes = try evaluate(position: position, history: history)
        if options.searchDepth > 0, let legalBest = position.legalMovesUCI.first {
            var table = games.removeValue(forKey: gameId) ?? ChessTranspositionTable(sizePowerOfTwo: 14)
            let cfg = ChessDeepSearchConfig(maxDepth: options.searchDepth, threads: 1)
            let deadline = ContinuousClock.now.advanced(by: .milliseconds(max(5, movetimeMs)))
            let search = ChessDeepSearch.search(
                position: position,
                deadline: deadline,
                table: &table,
                historyHashes: historyHashes,
                rootPriors: evalRes.policyByAction,
                config: cfg
            )
            games[gameId] = table
            let uci = search.bestUCI.isEmpty ? (evalRes.bestUCI ?? legalBest.uci) : search.bestUCI
            return try buildMoveChoice(
                action: search.bestAction, uci: uci, position: position,
                cp: Float(search.scoreCentipawns), depth: search.completedDepth, start: start
            )
        }
        guard let bestUCI = evalRes.bestUCI ?? position.legalMovesUCI.first?.uci else {
            throw NativeChessModelError.noLegalMoves
        }
        return LichessMoveChoice(
            uci: bestUCI,
            elapsedMs: elapsedMilliseconds(since: start),
            searchScoreCp: Float(evalRes.scoreCentipawns),
            depthBin: 1,
            usedPreSearchOverride: false
        )
    }

    private func buildMoveChoice(
        action: Int,
        uci: String,
        position: Chess,
        cp: Float,
        depth: Int,
        start: ContinuousClock.Instant
    ) throws -> LichessMoveChoice {
        let resolved: String
        if let mapped = position.uci(forAction: action), !mapped.isEmpty {
            resolved = mapped
        } else if !uci.isEmpty {
            resolved = uci
        } else if let first = position.legalMovesUCI.first?.uci {
            resolved = first
        } else {
            throw NativeChessModelError.noLegalMoves
        }
        return LichessMoveChoice(
            uci: resolved,
            elapsedMs: elapsedMilliseconds(since: start),
            searchScoreCp: cp,
            depthBin: depth,
            usedPreSearchOverride: false
        )
    }

    private func elapsedMilliseconds(since start: ContinuousClock.Instant) -> Double {
        let d = start.duration(to: .now)
        return Double(d.components.seconds) * 1000.0 + Double(d.components.attoseconds) / 1_000_000_000_000_000.0
    }
}

public struct NativeChessMoveSelector: LichessMoveSelector {
    public let actor: NativeChessModelActor
    private let defaultMoveTimeMs: Int?

    public init(actor: NativeChessModelActor, defaultMoveTimeMs: Int? = nil) {
        self.actor = actor
        self.defaultMoveTimeMs = defaultMoveTimeMs
    }

    public func selectMove(for request: LichessMoveRequest) async throws -> LichessMoveChoice {
        let remainingMs = request.botIsWhite ? request.state.wtime : request.state.btime
        let incrementMs = request.botIsWhite ? request.state.winc : request.state.binc
        let budgetMs = defaultMoveTimeMs ?? max(20, min(1_500, remainingMs / 35 + incrementMs / 2))
        return try await actor.selectMove(
            position: request.position,
            history: [],
            historyHashes: request.positionHistoryHashes,
            movetimeMs: budgetMs,
            gameId: request.gameId
        )
    }

    public func finishGame(gameId: String) async {
        await actor.finishGame(gameId: gameId)
    }

    public func releaseResources() async {
        await actor.releaseResources()
    }
}

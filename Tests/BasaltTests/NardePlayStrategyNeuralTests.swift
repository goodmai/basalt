import BasaltEnvs
import BasaltSolver
import BasaltSolverMLX
import Foundation
import MLX
import Synchronization
import Testing

private final class MultiBotMockTransport: PlayStrategyHTTPTransport {
    private let challenged = Mutex<[String]>([])

    func challengedHandles() -> [String] {
        challenged.withLock { $0 }
    }

    func data(for request: URLRequest) async throws -> PlayStrategyHTTPResponse {
        let path = request.url?.path ?? ""
        if path == "/api/account" {
            let json = #"{"id":"goodmai","username":"goodmai","title":"BOT"}"#
            return PlayStrategyHTTPResponse(statusCode: 200, body: Data(json.utf8))
        }
        if path.hasPrefix("/api/challenge/"), !path.hasSuffix("/cancel") {
            let handle = String(path.dropFirst("/api/challenge/".count))
            challenged.withLock { $0.append(handle) }
            let json = #"{"challenge":{"id":"ch_\#(handle)"}}"#
            return PlayStrategyHTTPResponse(statusCode: 200, body: Data(json.utf8))
        }
        return PlayStrategyHTTPResponse(statusCode: 200, body: Data("{}".utf8))
    }

    func lineStream(for request: URLRequest) async throws -> (
        statusCode: Int,
        headers: [String: String],
        lines: AsyncThrowingStream<String, Error>
    ) {
        let stream = AsyncThrowingStream<String, Error> { continuation in
            continuation.finish()
        }
        return (200, [:], stream)
    }
}

@Suite("TS-22 Narde Neural Evaluator & Multi-Bot PlayStrategy Dispatch (#1323)")
struct NardePlayStrategyNeuralTests {
    @Test("NardeNeuralBackgammonActor matches scalar NardeVariantEquityHead and drives 1-ply and 2-ply Expectiminimax")
    func neuralEvaluatorMatchesScalarAndSearches() async throws {
        let spec = EnvSpec(
            actionCount: 64,
            observationLength: UnifiedSolverToken.observationLength,
            vocabSize: 128,
            goalLength: UnifiedSolverToken.goalLength,
            goalVocabSize: 128,
            isTwoPlayer: true
        )
        var modelCfg = SolverModelConfig(spec: spec)
        modelCfg.latentDimensions = 512
        modelCfg.operatorDimensions = 512
        modelCfg.attentionHeads = 8
        let phase1 = SolverDualLatentModel(config: modelCfg, condLayers: 1, goalLayers: 1, seed: 7)
        let routerCfg = SystemTwoRouterConfig(ksClusters: 4, tacticalCount: 2, structuralCount: 2, topK: 2)
        let model = SolverSystemTwoModel(phase1: phase1, routerConfig: routerCfg, freezeActionHead: true)
        let normW = [Float](repeating: 1.0, count: 1536)
        let fc1 = try NardeDenseLayer(
            inFeatures: 1536, outFeatures: 512,
            weight: (0 ..< 512 * 1536).map { Float(($0 % 17) - 8) * 0.002 },
            bias: [Float](repeating: 0.01, count: 512)
        )
        let fc2 = try NardeDenseLayer(
            inFeatures: 512, outFeatures: 256,
            weight: (0 ..< 256 * 512).map { Float(($0 % 13) - 6) * 0.003 },
            bias: [Float](repeating: -0.01, count: 256)
        )
        let out = try NardeDenseLayer(
            inFeatures: 256, outFeatures: 5,
            weight: (0 ..< 5 * 256).map { Float(($0 % 11) - 5) * 0.005 },
            bias: [0.1, -0.2, -0.3, -0.1, -0.4]
        )
        let variantHead = try NardeVariantEquityHead(
            adapterName: "backgammon_short", normWeight: normW, fc1: fc1, fc2: fc2, out: out
        )
        let start = BackgammonNardeEnv(variant: .shortBackgammon)
        let roll = try BackgammonDiceRoll(die1: 3, die2: 1)
        let transitions = start.legalTransitions(for: roll)
        #expect(!transitions.isEmpty)

        let obs = start.observationTokens(roll: nil)
        let obsArr = MLXArray(obs.map(Int32.init)).reshaped(1, obs.count)
        let goal = start.goalTokens(solverToMove: true)
        let goalArr = MLXArray(goal.map(Int32.init)).reshaped(1, goal.count)
        let hGoal = model.phase1.goalEncoder.encodeGoalTokens(goalArr)
        let zSub = model.projectGoalToConditionSpace(SolverMath.rmsNorm0(MLX.mean(hGoal, axis: 1))).expandedDimensions(axis: 1)
        let zc = model.phase1.condEncoder(obsArr)
        let cross = model.phase1.crossSynth(zCond: zc, hSubTemplate: zSub)
        let feat = MLX.concatenated([cross.zTildeCond, cross.zTildeSub, cross.delta], axis: -1)
        MLX.eval(feat)
        let cpuEst = try variantHead.evaluate(latentFeatures: feat.asArray(Float.self))

        let actor = NardeNeuralBackgammonActor(model: model, variantHead: variantHead, variant: .shortBackgammon)
        let batch = await actor.evaluateBatch([start, transitions[0].nextEnv])
        #expect(batch.count == 2)
        for est in batch {
            #expect(est.cubelessEquity.isFinite)
            #expect(est.pWin >= 0 && est.pWin <= 1)
        }
        #expect(abs(batch[0].cubelessEquity - cpuEst.cubelessEquity) < 1e-4)

        let r1 = await actor.chooseBestTurn(position: start, roll: roll, plyDepth: 1)
        let r2 = await actor.chooseBestTurn(position: start, roll: roll, plyDepth: 2, topK: 4)
        #expect(!r1.bestMove.steps.isEmpty)
        #expect(!r2.bestMove.steps.isEmpty)
        #expect(r2.expectedEquity.isFinite && r2.nodesEvaluated > r1.nodesEvaluated)

        let liveReplay = try PlayStrategyBackgammonCodec.reconstruct(
            variant: .backgammon,
            initialFen: "5S,3,3s,1,5s,4,2S/5s,3,3S,1,5S,4,2s[] - - w 0 0 - 1",
            moves: ["6/1,e1f1,a2f1,endturn"]
        )
        #expect(liveReplay.activePlayer == .black)
        #expect(liveReplay.phase == .awaitingRoll)

        let blackFirstReplay = try PlayStrategyBackgammonCodec.reconstruct(
            variant: .backgammon,
            initialFen: "5S,3,3s,1,5s,4,2S/5s,3,3S,1,5S,4,2s[] - - b 0 0 - 1",
            moves: ["6/5", "a1e2,e2k2,endturn"]
        )
        #expect(blackFirstReplay.activePlayer == .white)
        #expect(blackFirstReplay.phase == .awaitingRoll)

        var ownBear = [UInt8](repeating: 0, count: 24)
        var oppBear = [UInt8](repeating: 0, count: 24)
        ownBear[0] = 1
        oppBear[23] = 2
        let bearSnap = BackgammonBoardSnapshot(
            variant: .shortBackgammon,
            ownPoints: ownBear,
            oppPoints: oppBear,
            counts: BackgammonBoardCounts(ownBar: 0, oppBar: 0, ownBorneOff: 14, oppBorneOff: 13)
        )
        let bearEnv = try BackgammonNardeEnv(snapshot: bearSnap)
        let bearMoves = bearEnv.legalTransitions(for: try BackgammonDiceRoll(die1: 3, die2: 1))
        #expect(!bearMoves.isEmpty)
        #expect(PlayStrategyBackgammonCodec.finishesGame(bearMoves[0].move, from: bearEnv))
        let winWire = try PlayStrategyBackgammonCodec.encodeWireMoves(
            bearMoves[0].move, sideToMove: .white, appendEndTurn: false
        )
        #expect(winWire == ["^l1"])
    }

    @Test("PlayStrategyBotRunner dispatches comma-separated multi-bot targets up to maxConcurrent")
    func multiBotChallengeDispatch() async throws {
        let transport = MultiBotMockTransport()
        let client = try PlayStrategyBotClient(baseURLString: "https://playstrategy.org", token: "tok_test", transport: transport)
        var filter = PlayStrategyChallengeFilterConfig(botsOnly: true, allowedVariants: [.backgammon], maxConcurrentGames: 3)
        filter.allowedTimeControls = []
        var cfg = PlayStrategyMatchSessionConfig(
            filter: filter,
            challengeBot: "GNUBG-Level1, GNUBG-Level2, PS-Greedy-One-Move",
            maxGames: 3,
            ratedChallenges: false,
            scorecardPath: nil
        )
        cfg.outgoingVariant = .backgammon
        cfg.outgoingChallengeTimeout = .zero
        let runner = PlayStrategyBotRunner(
            client: client,
            moveSelector: PlayStrategyNativeMoveSelector(),
            config: cfg,
            tokenForRedaction: "tok_test",
            sleep: { _ in },
            logHandler: { _ in }
        )
        _ = try await runner.runSession()
        #expect(transport.challengedHandles() == ["GNUBG-Level1", "GNUBG-Level2", "PS-Greedy-One-Move"])
    }
}

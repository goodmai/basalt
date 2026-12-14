import BasaltEnvs
import BasaltSolver
import Foundation
import MLX
import MLXNN

private struct MLXNardeEquityHead {
    let normWeight: MLXArray
    let fc1WeightT: MLXArray
    let fc1Bias: MLXArray
    let fc2WeightT: MLXArray
    let fc2Bias: MLXArray
    let outWeightT: MLXArray
    let outBias: MLXArray
    let rmsEps: Float

    init(_ head: NardeVariantEquityHead) {
        self.normWeight = MLXArray(head.normWeight).reshaped(1, head.normWeight.count)
        self.fc1WeightT = MLXArray(head.fc1.weight)
            .reshaped(head.fc1.outFeatures, head.fc1.inFeatures)
            .transposed()
        self.fc1Bias = MLXArray(head.fc1.bias)
        self.fc2WeightT = MLXArray(head.fc2.weight)
            .reshaped(head.fc2.outFeatures, head.fc2.inFeatures)
            .transposed()
        self.fc2Bias = MLXArray(head.fc2.bias)
        self.outWeightT = MLXArray(head.out.weight)
            .reshaped(head.out.outFeatures, head.out.inFeatures)
            .transposed()
        self.outBias = MLXArray(head.out.bias)
        self.rmsEps = head.rmsEps
    }

    func forwardLogits(_ feat: MLXArray) -> MLXArray {
        let f = feat.asType(.float32)
        let invRms = MLX.rsqrt(MLX.mean(f * f, axis: -1, keepDims: true) + MLXArray(rmsEps))
        let normed = f * invRms * normWeight
        let h1 = MLXNN.silu(MLX.matmul(normed, fc1WeightT) + fc1Bias)
        let h2 = MLXNN.silu(MLX.matmul(h1, fc2WeightT) + fc2Bias)
        return MLX.matmul(h2, outWeightT) + outBias
    }
}

public actor NardeNeuralBackgammonActor {
    private static let maxBatchChunk = 1024

    private let model: SolverSystemTwoModel
    private let head: MLXNardeEquityHead
    private let zSubTemplate: MLXArray
    private let variant: BackgammonVariant

    public init(
        checkpointDirectory: URL,
        variant: BackgammonVariant = .shortBackgammon
    ) throws {
        let adapterName = variant == .shortBackgammon ? "backgammon_short" : "narde_long"
        let loaded = try SolverCheckpointLoader.load(from: checkpointDirectory, domainAdapter: adapterName)
        let headURL = checkpointDirectory.appending(path: NardeExpertBundle.defaultEquityHeadFilename)
        let fullHead = try NardeStochasticEquityHead.load(from: headURL)
        self.init(model: loaded.model, variantHead: fullHead.head(for: variant), variant: variant)
    }

    public init(
        model: SolverSystemTwoModel,
        variantHead: NardeVariantEquityHead,
        variant: BackgammonVariant = .shortBackgammon
    ) {
        self.model = model
        self.head = MLXNardeEquityHead(variantHead)
        self.variant = variant
        let goalTokens = BackgammonNardeEnv(variant: variant).goalTokens(solverToMove: true)
        let goalArray = MLXArray(goalTokens.map(Int32.init)).reshaped(1, goalTokens.count)
        let hGoal = model.phase1.goalEncoder.encodeGoalTokens(goalArray)
        let z0g = SolverMath.rmsNorm0(MLX.mean(hGoal, axis: 1))
        let zSub = model.projectGoalToConditionSpace(z0g).expandedDimensions(axis: 1)
        MLX.eval(zSub)
        self.zSubTemplate = zSub
    }

    public func evaluateBatch(_ envs: [BackgammonNardeEnv]) -> [BackgammonEquityEstimate] {
        guard !envs.isEmpty else { return [] }
        var results = [BackgammonEquityEstimate](repeating: BackgammonEquityEstimate(pWin: 0.5), count: envs.count)
        var pendingIndices: [Int] = []
        pendingIndices.reserveCapacity(envs.count)
        for (idx, env) in envs.enumerated() {
            if let terminal = BackgammonEquityEstimate.terminal(env.outcome, perspective: env.sideToMove) {
                results[idx] = terminal
            } else {
                pendingIndices.append(idx)
            }
        }
        var cursor = 0
        while cursor < pendingIndices.count {
            let end = min(cursor + Self.maxBatchChunk, pendingIndices.count)
            let slice = Array(pendingIndices[cursor ..< end])
            let chunkEstimates = runChunkForward(indices: slice, envs: envs)
            for (localIdx, originalIdx) in slice.enumerated() {
                results[originalIdx] = chunkEstimates[localIdx]
            }
            cursor = end
        }
        return results
    }

    public func chooseBestTurn(
        position: BackgammonNardeEnv,
        roll: BackgammonDiceRoll,
        plyDepth: Int = 2,
        topK: Int = 8
    ) -> BackgammonSearchResult {
        let transitions = position.legalTransitions(for: roll)
        guard !transitions.isEmpty else {
            let passMove = BackgammonTurnMove(steps: [], resultingHash: position.zobristHash)
            let est = evaluateBatch([position])[0]
            return BackgammonSearchResult(
                bestMove: passMove, expectedEquity: est.cubelessEquity,
                leafEstimate: est, nodesEvaluated: 1, ttHits: 0, candidatesConsidered: 0
            )
        }
        let onePly = scoreOnePly(transitions: transitions, mover: position.sideToMove)
        if plyDepth <= 1 || onePly.count == 1 {
            let top = onePly[0]
            return BackgammonSearchResult(
                bestMove: top.transition.move, expectedEquity: top.estimate.cubelessEquity,
                leafEstimate: top.estimate, nodesEvaluated: onePly.count,
                ttHits: 0, candidatesConsidered: onePly.count
            )
        }
        return evaluateTwoPlyShortlist(onePly: onePly, topK: max(1, topK))
    }

    private func runChunkForward(
        indices: [Int],
        envs: [BackgammonNardeEnv]
    ) -> [BackgammonEquityEstimate] {
        let count = indices.count
        let obsLen = UnifiedSolverToken.observationLength
        var flatTokens = [Int32](repeating: 0, count: count * obsLen)
        var scratch = [UInt8](repeating: 0, count: obsLen)
        for (row, envIdx) in indices.enumerated() {
            envs[envIdx].writeObservation(into: &scratch, at: 0, roll: nil)
            let base = row * obsLen
            for col in 0 ..< obsLen {
                flatTokens[base + col] = Int32(scratch[col])
            }
        }
        let obsArray = MLXArray(flatTokens).reshaped(count, obsLen)
        let zc = model.phase1.condEncoder(obsArray)
        let cross = model.phase1.crossSynth(zCond: zc, hSubTemplate: zSubTemplate)
        let feat = MLX.concatenated([cross.zTildeCond, cross.zTildeSub, cross.delta], axis: -1)
        let logits = head.forwardLogits(feat)
        MLX.eval(logits)
        let raw = logits.asArray(Float.self)
        var estimates: [BackgammonEquityEstimate] = []
        estimates.reserveCapacity(count)
        for row in 0 ..< count {
            let base = row * 5
            estimates.append(Self.decodeLogits(
                raw[base], raw[base + 1], raw[base + 2], raw[base + 3], raw[base + 4]
            ))
        }
        return estimates
    }
}

extension NardeNeuralBackgammonActor {
    private func scoreOnePly(
        transitions: [BackgammonTransition],
        mover: BackgammonPlayer
    ) -> [(transition: BackgammonTransition, estimate: BackgammonEquityEstimate)] {
        let envs = transitions.map(\.nextEnv)
        let rawEstimates = evaluateBatch(envs)
        var scored: [(transition: BackgammonTransition, estimate: BackgammonEquityEstimate)] = []
        scored.reserveCapacity(transitions.count)
        for (idx, tr) in transitions.enumerated() {
            let est = BackgammonEquityEstimate.terminal(tr.nextEnv.outcome, perspective: mover)
                ?? rawEstimates[idx].negated()
            scored.append((tr, est))
        }
        scored.sort { lhs, rhs in
            if lhs.estimate.cubelessEquity != rhs.estimate.cubelessEquity {
                return lhs.estimate.cubelessEquity > rhs.estimate.cubelessEquity
            }
            return lhs.transition.move.notation < rhs.transition.move.notation
        }
        return scored
    }

    private struct TwoPlyExpansion {
        var uniqueEnvs: [BackgammonNardeEnv] = []
        var hashToIdx: [UInt64: Int] = [:]
        var branches: [[(rollProb: Double, leafIndices: [Int])]] = []
        var terminalOverrides: [Int: Double] = [:]
        var totalLeaves = 0
    }

    private func evaluateTwoPlyShortlist(
        onePly: [(transition: BackgammonTransition, estimate: BackgammonEquityEstimate)],
        topK: Int
    ) -> BackgammonSearchResult {
        let shortlist = Array(onePly.prefix(topK))
        let exp = collectTwoPlyLeaves(shortlist: shortlist)
        let leafEstimates = evaluateBatch(exp.uniqueEnvs)
        var bestIdx = 0
        var bestVal = -Double.infinity
        for (cIdx, cand) in shortlist.enumerated() {
            let val = candidateTwoPlyEquity(cand: cand, rolls: exp.branches[cIdx], exp: exp, leafEstimates: leafEstimates)
            if val > bestVal {
                bestVal = val
                bestIdx = cIdx
            }
        }
        let chosen = shortlist[bestIdx]
        return BackgammonSearchResult(
            bestMove: chosen.transition.move,
            expectedEquity: bestVal,
            leafEstimate: chosen.estimate,
            nodesEvaluated: onePly.count + exp.uniqueEnvs.count,
            ttHits: max(0, exp.totalLeaves - exp.uniqueEnvs.count),
            candidatesConsidered: shortlist.count
        )
    }

    private func collectTwoPlyLeaves(
        shortlist: [(transition: BackgammonTransition, estimate: BackgammonEquityEstimate)]
    ) -> TwoPlyExpansion {
        var exp = TwoPlyExpansion()
        for cand in shortlist {
            if cand.transition.nextEnv.outcome.isTerminal {
                exp.branches.append([])
                continue
            }
            let oppEnv = cand.transition.nextEnv
            var rollEntries: [(rollProb: Double, leafIndices: [Int])] = []
            for oppRoll in BackgammonDiceRoll.all21 {
                let oppMoves = oppEnv.legalTransitions(for: oppRoll)
                var idxs: [Int] = []
                if oppMoves.isEmpty {
                    let passed = oppEnv.flippedPerspective()
                    idxs.append(intern(passed, unique: &exp.uniqueEnvs, map: &exp.hashToIdx))
                } else {
                    idxs.reserveCapacity(oppMoves.count)
                    for om in oppMoves {
                        let next = om.nextEnv
                        let idx = intern(next, unique: &exp.uniqueEnvs, map: &exp.hashToIdx)
                        if let term = BackgammonEquityEstimate.terminal(next.outcome, perspective: oppEnv.sideToMove) {
                            exp.terminalOverrides[idx] = term.cubelessEquity
                        }
                        idxs.append(idx)
                    }
                }
                exp.totalLeaves += idxs.count
                rollEntries.append((oppRoll.probability, idxs))
            }
            exp.branches.append(rollEntries)
        }
        return exp
    }

    private func candidateTwoPlyEquity(
        cand: (transition: BackgammonTransition, estimate: BackgammonEquityEstimate),
        rolls: [(rollProb: Double, leafIndices: [Int])],
        exp: TwoPlyExpansion,
        leafEstimates: [BackgammonEquityEstimate]
    ) -> Double {
        if cand.transition.nextEnv.outcome.isTerminal {
            return cand.estimate.cubelessEquity
        }
        var expected = 0.0
        for entry in rolls {
            var oppBest = -Double.infinity
            for leafIdx in entry.leafIndices {
                let eq = exp.terminalOverrides[leafIdx] ?? leafEstimates[leafIdx].negated().cubelessEquity
                if eq > oppBest { oppBest = eq }
            }
            expected += entry.rollProb * (-oppBest)
        }
        return expected
    }

    private func intern(
        _ env: BackgammonNardeEnv,
        unique: inout [BackgammonNardeEnv],
        map: inout [UInt64: Int]
    ) -> Int {
        let h = env.zobristHash
        if let existing = map[h] { return existing }
        let idx = unique.count
        unique.append(env)
        map[h] = idx
        return idx
    }

    private static func decodeLogits(
        _ l0: Float, _ l1: Float, _ l2: Float, _ l3: Float, _ l4: Float
    ) -> BackgammonEquityEstimate {
        let pWin = sigmoid(Double(l0))
        let pGammon = pWin * sigmoid(Double(l1))
        let pBackgammon = pGammon * sigmoid(Double(l2))
        let pLoseGammon = (1.0 - pWin) * sigmoid(Double(l3))
        let pLoseBackgammon = pLoseGammon * sigmoid(Double(l4))
        return BackgammonEquityEstimate(
            pWin: pWin, pGammon: pGammon, pBackgammon: pBackgammon,
            pLoseGammon: pLoseGammon, pLoseBackgammon: pLoseBackgammon
        )
    }

    private static func sigmoid(_ x: Double) -> Double {
        1.0 / (1.0 + exp(-max(-60.0, min(60.0, x))))
    }
}

public actor PlayStrategyNardeMoveSelector: PlayStrategyMoveSelector {
    private let fallback: PlayStrategyNativeMoveSelector
    private let nardeActor: NardeNeuralBackgammonActor
    private let backgammonPlies: Int

    public init(
        fallback: PlayStrategyNativeMoveSelector,
        nardeActor: NardeNeuralBackgammonActor,
        backgammonPlies: Int = 2
    ) {
        self.fallback = fallback
        self.nardeActor = nardeActor
        self.backgammonPlies = max(1, min(2, backgammonPlies))
    }

    public func finishGame(gameId: String) async {
        await fallback.finishGame(gameId: gameId)
    }

    public func selectMoves(for request: PlayStrategyMoveRequest) async throws -> PlayStrategyMovePlan? {
        guard request.state.isOngoing else { return nil }
        switch request.variant.canonical {
        case .backgammon, .nackgammon:
            return try await selectNeuralBackgammonMoves(for: request)
        default:
            return try await fallback.selectMoves(for: request)
        }
    }

    private func selectNeuralBackgammonMoves(for request: PlayStrategyMoveRequest) async throws -> PlayStrategyMovePlan? {
        let start = ContinuousClock.now
        let replay = try PlayStrategyBackgammonCodec.reconstruct(
            variant: request.variant,
            initialFen: request.initialFen,
            moves: request.state.moveList
        )
        let botPlayer: BackgammonPlayer = request.botIsWhite ? .white : .black
        guard replay.activePlayer == botPlayer else { return nil }
        switch replay.phase {
        case .finished:
            return nil
        case .awaitingRoll:
            return PlayStrategyMovePlan(wireMoves: ["roll"], elapsedMs: elapsedMs(since: start), score: 0)
        case .awaitingEndTurn:
            return PlayStrategyMovePlan(wireMoves: ["endturn"], elapsedMs: elapsedMs(since: start), score: 0)
        case .awaitingCubeResponse(let offerer):
            let receiver = offerer.opponent
            let perspective = replay.env.sideToMove == receiver ? replay.env : replay.env.flippedPerspective()
            let equity = await nardeActor.evaluateBatch([perspective])[0].cubelessEquity
            let action: PlayStrategyBackgammonAction = equity >= -0.50 ? .cubeAccept : .cubeReject
            return PlayStrategyMovePlan(wireMoves: [action.uci], elapsedMs: elapsedMs(since: start), score: equity)
        case .awaitingMoves(let roll, let playedSteps, _):
            if playedSteps.isEmpty {
                let result = await nardeActor.chooseBestTurn(
                    position: replay.env, roll: roll, plyDepth: backgammonPlies
                )
                let endsGame = PlayStrategyBackgammonCodec.finishesGame(result.bestMove, from: replay.env)
                let wire = try PlayStrategyBackgammonCodec.encodeWireMoves(
                    result.bestMove, sideToMove: replay.env.sideToMove, appendEndTurn: !endsGame
                )
                return PlayStrategyMovePlan(
                    wireMoves: wire, elapsedMs: elapsedMs(since: start), score: result.expectedEquity
                )
            }
            return try await completePartialNeuralTurn(replay: replay, roll: roll, playedSteps: playedSteps, start: start)
        }
    }

    private func completePartialNeuralTurn(
        replay: PlayStrategyBackgammonReplayState,
        roll: BackgammonDiceRoll,
        playedSteps: [BackgammonStep],
        start: ContinuousClock.Instant
    ) async throws -> PlayStrategyMovePlan {
        let transitions = replay.turnStartEnv.legalTransitions(for: roll)
        let matching = transitions.filter { tr in
            tr.move.steps.count >= playedSteps.count
                && Array(tr.move.steps.prefix(playedSteps.count)) == playedSteps
        }
        guard !matching.isEmpty else {
            return PlayStrategyMovePlan(wireMoves: ["endturn"], elapsedMs: elapsedMs(since: start), score: 0)
        }
        let estimates = await nardeActor.evaluateBatch(matching.map(\.nextEnv))
        var bestIdx = 0
        var bestEq = -Double.infinity
        for (idx, est) in estimates.enumerated() {
            let eq = est.negated().cubelessEquity
            if eq > bestEq {
                bestEq = eq
                bestIdx = idx
            }
        }
        let suffix = Array(matching[bestIdx].move.steps.dropFirst(playedSteps.count))
        var out: [String] = []
        for step in suffix {
            out.append(try PlayStrategyBackgammonCodec.encodeStep(step, sideToMove: replay.env.sideToMove).uci)
        }
        if !PlayStrategyBackgammonCodec.finishesGame(matching[bestIdx].move, from: replay.turnStartEnv) {
            out.append("endturn")
        }
        return PlayStrategyMovePlan(wireMoves: out, elapsedMs: elapsedMs(since: start), score: bestEq)
    }

    private func elapsedMs(since start: ContinuousClock.Instant) -> Double {
        let d = start.duration(to: .now)
        return Double(d.components.seconds) * 1_000.0 + Double(d.components.attoseconds) / 1e15
    }
}

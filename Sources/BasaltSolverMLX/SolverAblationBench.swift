import BasaltCore
import BasaltEnvs
import BasaltSolver
import Foundation
import MLX

public enum SolverAblationVariant: String, Sendable, CaseIterable {
    case full
    case baselineDense
    case flatMLP
    case noEMeans
    case fixedDepth1
    case fixedDepth8
    case fixedDepth32
    case noMSub
    case noMotivation
    case noPredictor
}

public struct AblationMetricsRow: Sendable {
    public let variant: SolverAblationVariant
    public let environment: String
    public let primaryMetric: Double
    public let smoothedElo: Double
    public let avgTotalFLOPsPerEpisode: Double
    public let avgSearchOnlyFLOPsPerEpisode: Double
    public let avgEnvStepsPerEpisode: Double
    public let avgMsPerEpisode: Double
    public let rawPValue: Double
    public let perDepthHolmP: Double
    public let outcomes: [Float]
}

public enum SolverAblationRunner {
    public static func evaluateRubik(
        actor: SolverLatentActor,
        variant: SolverAblationVariant,
        positions: [(start: RubikCube, distance: Int)],
        budgetPerEpisode: Int = 20000,
        maxSteps: Int = 40
    ) async throws -> AblationMetricsRow {
        let costs = SolverFLOPsCosts()
        let goal = RubikCube().goalTokens(solverToMove: true)
        await actor.resetGoal(goalTokens: goal)
        var scores: [Float] = []
        var flopsTotal: [Double] = []
        var flopsSearch: [Double] = []
        var envSteps: [Double] = []
        let t0 = CFAbsoluteTimeGetCurrent()

        for (cube, _) in positions {
            var state = cube
            var budget = SolverResourceBudget(maxSteps: maxSteps, totalFlops: budgetPerEpisode, flopsBase: Int(costs.baseCost), flopsPerSim: Int(costs.simCost))
            var stepsTaken = 0
            var epFlops = 0.0
            var epSearchFlops = 0.0
            var epEnvSteps = 0
            var trace = EpisodeMotivationTrace(twoPlayer: false)
            while state.outcome == .ongoing, stepsTaken < maxSteps, budget.canRunRoot {
                let mot = variant == .noMotivation
                    ? MotivationOutput.neutral
                    : trace.step(MotivationStepInput(dRemOnPrevSub: 10, dRemOnCurrentSub: 10, valueNow: 0))
                let effMot = variant == .noMSub ? MotivationOutput(focus: mot.focus, curiosity: mot.curiosity, shift: 0, resetToGlobalGoal: mot.resetToGlobalGoal, rho: mot.rho, branchPruneRate: mot.branchPruneRate) : mot
                let depthCfg = configuredDepth(variant: variant)
                let opts = SearchStepOptions(
                    sampleDepth: false,
                    useEncoderInsteadOfPredictor: variant == .noPredictor,
                    temperature: 0,
                    vPrune: -0.9)
                let summary = try await actor.searchMove(state: state, motivation: effMot, depthConfig: depthCfg, budget: &budget, options: opts)
                _ = try? state.step(summary.chosenAction)
                stepsTaken += 1
                epFlops += Double(summary.flopsSpent)
                epSearchFlops += Double(max(0, summary.flopsSpent - budget.flopsBase))
                epEnvSteps += summary.envSteps
            }
            scores.append(state.outcome == .solved ? 1.0 : 0.0)
            flopsTotal.append(epFlops)
            flopsSearch.append(epSearchFlops)
            envSteps.append(Double(epEnvSteps))
        }
        let ms = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0 / Double(max(1, positions.count))
        let meanScore = Double(scores.reduce(0, +)) / Double(max(1, scores.count))
        return AblationMetricsRow(
            variant: variant, environment: "rubik", primaryMetric: meanScore, smoothedElo: 0,
            avgTotalFLOPsPerEpisode: flopsTotal.reduce(0, +) / Double(max(1, flopsTotal.count)),
            avgSearchOnlyFLOPsPerEpisode: flopsSearch.reduce(0, +) / Double(max(1, flopsSearch.count)),
            avgEnvStepsPerEpisode: envSteps.reduce(0, +) / Double(max(1, envSteps.count)),
            avgMsPerEpisode: ms, rawPValue: 1.0, perDepthHolmP: 1.0, outcomes: scores)
    }

    private struct CheckersMatchup {
        let actor: SolverLatentActor
        let opponent: SolverLatentActor
        let variant: SolverAblationVariant
        let maxSteps: Int
    }

    private struct CheckersGameResult {
        let point: Double
        let totalFlops: Double
        let searchFlops: Double
        let envSteps: Int
    }

    public static func evaluateCheckersBallots(
        actor: SolverLatentActor,
        opponentActor: SolverLatentActor,
        variant: SolverAblationVariant,
        ballots: [CheckersBallot],
        maxSteps: Int = 80
    ) async throws -> AblationMetricsRow {
        await actor.resetGoal(goalTokens: Checkers().goalTokens(solverToMove: true))
        await opponentActor.resetGoal(goalTokens: Checkers().goalTokens(solverToMove: true))
        let matchup = CheckersMatchup(actor: actor, opponent: opponentActor, variant: variant, maxSteps: maxSteps)
        var wins = 0.0; var draws = 0.0; var games = 0.0
        var pairScores: [Float] = []
        var flopsTotal: [Double] = []; var flopsSearch: [Double] = []; var envSteps: [Double] = []
        let t0 = CFAbsoluteTimeGetCurrent()

        for ballot in ballots {
            for swapColor in [false, true] {
                let res = try await playCheckersGame(start: ballot.start, matchup: matchup, swapColor: swapColor)
                if res.point == 1.0 { wins += 1 } else if res.point == 0.5 { draws += 1 }
                games += 1
                pairScores.append(Float(res.point))
                flopsTotal.append(res.totalFlops); flopsSearch.append(res.searchFlops); envSteps.append(Double(res.envSteps))
            }
        }
        let ms = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0 / max(1, games)
        return AblationMetricsRow(
            variant: variant, environment: "checkers", primaryMetric: (wins + 0.5 * draws) / max(1, games),
            smoothedElo: PairedTestStatistics.smoothedEloDelta(wins: wins, draws: draws, totalGames: games),
            avgTotalFLOPsPerEpisode: flopsTotal.reduce(0, +) / Double(max(1, flopsTotal.count)),
            avgSearchOnlyFLOPsPerEpisode: flopsSearch.reduce(0, +) / Double(max(1, flopsSearch.count)),
            avgEnvStepsPerEpisode: envSteps.reduce(0, +) / Double(max(1, envSteps.count)),
            avgMsPerEpisode: ms, rawPValue: 1.0, perDepthHolmP: 1.0, outcomes: pairScores)
    }

    private static func playCheckersGame(start: Checkers, matchup: CheckersMatchup, swapColor: Bool) async throws -> CheckersGameResult {
        let costs = SolverFLOPsCosts()
        var pos = start
        let gameBudget = matchup.maxSteps * (Int(costs.baseCost) + 32 * Int(costs.simCost))
        var bA = SolverResourceBudget(maxSteps: matchup.maxSteps, totalFlops: gameBudget, flopsBase: Int(costs.baseCost), flopsPerSim: Int(costs.simCost))
        var bB = bA
        var epFlops = 0.0; var epSearch = 0.0; var epEnv = 0; var plies = 0
        var isFirstAgentTurn = !swapColor
        while pos.outcome == .ongoing, plies < matchup.maxSteps, !pos.legalMask.isEmpty {
            guard (isFirstAgentTurn ? bA.canRunRoot : bB.canRunRoot) else { break }
            let stepOut: SearchStepSummary
            if isFirstAgentTurn {
                stepOut = try await matchup.actor.searchMove(
                    state: pos, motivation: MotivationOutput.neutral,
                    depthConfig: configuredDepth(variant: matchup.variant), budget: &bA,
                    options: SearchStepOptions(useEncoderInsteadOfPredictor: matchup.variant == .noPredictor))
                epFlops += Double(stepOut.flopsSpent)
                epSearch += Double(max(0, stepOut.flopsSpent - bA.flopsBase))
                epEnv += stepOut.envSteps
            } else {
                stepOut = try await matchup.opponent.searchMove(
                    state: pos, motivation: MotivationOutput.neutral,
                    depthConfig: configuredDepth(variant: .baselineDense), budget: &bB)
            }
            guard let res = try? pos.step(stepOut.chosenAction) else { break }
            if res.sideToMoveChanged { isFirstAgentTurn.toggle() }
            plies += 1
        }
        let point = pos.outcome == .sideToMoveLost ? (isFirstAgentTurn ? 0.0 : 1.0) : 0.5
        return CheckersGameResult(point: point, totalFlops: epFlops, searchFlops: epSearch, envSteps: epEnv)
    }

    static func configuredDepth(variant: SolverAblationVariant) -> DepthRegulatorConfig {
        switch variant {
        case .fixedDepth1: return DepthRegulatorConfig(weights: DepthRegulatorWeights(distance: 0, focus: 0, curiosity: 0, entropy: 0), bias: -10.0)
        case .fixedDepth8: return DepthRegulatorConfig(weights: DepthRegulatorWeights(distance: 0, focus: 0, curiosity: 0, entropy: 0), bias: 0.4)
        case .fixedDepth32: return DepthRegulatorConfig(weights: DepthRegulatorWeights(distance: 0, focus: 0, curiosity: 0, entropy: 0), bias: 10.0)
        default: return DepthRegulatorConfig()
        }
    }
}

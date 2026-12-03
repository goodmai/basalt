import BasaltCore
import BasaltEnvs
import BasaltSolver
import Foundation
import MLX

extension SolverAblationRunner {
    public static func evaluateChessPuzzles(
        actor: SolverLatentActor,
        opponentActor: SolverLatentActor,
        variant: SolverAblationVariant,
        puzzles: [Chess],
        maxPlies: Int = 10
    ) async throws -> AblationMetricsRow {
        try await evaluateChessSuite(
            actor: actor, opponentActor: opponentActor, variant: variant,
            puzzles: puzzles, maxPlies: maxPlies, environment: "chess")
    }

    public static func evaluateChess960Puzzles(
        actor: SolverLatentActor,
        opponentActor: SolverLatentActor,
        variant: SolverAblationVariant,
        puzzles: [Chess],
        maxPlies: Int = 10
    ) async throws -> AblationMetricsRow {
        try await evaluateChessSuite(
            actor: actor, opponentActor: opponentActor, variant: variant,
            puzzles: puzzles, maxPlies: maxPlies, environment: "chess960")
    }

    private static func evaluateChessSuite(
        actor: SolverLatentActor,
        opponentActor: SolverLatentActor,
        variant: SolverAblationVariant,
        puzzles: [Chess],
        maxPlies: Int,
        environment: String
    ) async throws -> AblationMetricsRow {
        let costs = SolverFLOPsCosts()
        await actor.resetGoal(goalTokens: Chess().goalTokens(solverToMove: true))
        await opponentActor.resetGoal(goalTokens: Chess().goalTokens(solverToMove: true))
        var scores: [Float] = []
        var flopsTotal: [Double] = []
        var flopsSearch: [Double] = []
        var envSteps: [Double] = []
        let t0 = CFAbsoluteTimeGetCurrent()

        for puzzle in puzzles {
            var pos = puzzle
            let epCap = maxPlies * (Int(costs.baseCost) + 32 * Int(costs.simCost))
            var bA = SolverResourceBudget(maxSteps: maxPlies, totalFlops: epCap, flopsBase: Int(costs.baseCost), flopsPerSim: Int(costs.simCost))
            var bB = bA
            var epFlops = 0.0; var epSearch = 0.0; var epEnv = 0; var plies = 0
            var solverTurn = true
            while pos.outcome == .ongoing, plies < maxPlies, !pos.legalMask.isEmpty {
                guard (solverTurn ? bA.canRunRoot : bB.canRunRoot) else { break }
                let stepOut: SearchStepSummary
                if solverTurn {
                    stepOut = try await actor.searchMove(
                        state: pos, motivation: MotivationOutput.neutral,
                        depthConfig: configuredDepth(variant: variant), budget: &bA,
                        options: SearchStepOptions(useEncoderInsteadOfPredictor: variant == .noPredictor))
                    epFlops += Double(stepOut.flopsSpent)
                    epSearch += Double(max(0, stepOut.flopsSpent - bA.flopsBase))
                    epEnv += stepOut.envSteps
                } else {
                    stepOut = try await opponentActor.searchMove(
                        state: pos, motivation: MotivationOutput.neutral,
                        depthConfig: configuredDepth(variant: .baselineDense), budget: &bB)
                }
                guard let res = try? pos.step(stepOut.chosenAction) else { break }
                if res.sideToMoveChanged { solverTurn.toggle() }
                plies += 1
            }
            let solvedMate = pos.outcome == .sideToMoveLost && !solverTurn
            scores.append(solvedMate ? 1.0 : 0.0)
            flopsTotal.append(epFlops); flopsSearch.append(epSearch); envSteps.append(Double(epEnv))
        }
        let ms = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0 / Double(max(1, puzzles.count))
        let meanScore = Double(scores.reduce(0, +)) / Double(max(1, scores.count))
        return AblationMetricsRow(
            variant: variant, environment: environment, primaryMetric: meanScore, smoothedElo: 0,
            avgTotalFLOPsPerEpisode: flopsTotal.reduce(0, +) / Double(max(1, flopsTotal.count)),
            avgSearchOnlyFLOPsPerEpisode: flopsSearch.reduce(0, +) / Double(max(1, flopsSearch.count)),
            avgEnvStepsPerEpisode: envSteps.reduce(0, +) / Double(max(1, envSteps.count)),
            avgMsPerEpisode: ms, rawPValue: 1.0, perDepthHolmP: 1.0, outcomes: scores)
    }
}

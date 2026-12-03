import ArgumentParser
import BasaltBench
import BasaltCore
import BasaltEnvs
import BasaltSolver
import BasaltSolverMLX
import Foundation
import MLX
import MLXOptimizers

extension SolverCommand {
    struct Ablate: AsyncParsableCommand {
        static let configuration = CommandConfiguration(abstract: "Run TS-06 paired ablations and TS-07 teacher comparisons under GPULock")

        @Option(name: .long, help: "Environment: rubik | checkers | chess.")
        var env: String = "rubik"

        @Option(name: .long, help: "Teacher mode: oracle | none.")
        var teacher: String = "oracle"

        @Option(name: .long, help: "Latent dimension.")
        var dim: Int = 256

        @Option(name: .long, help: "Episodes / ballots count.")
        var episodes: Int = 32

        @Option(name: .long, help: "Phase 2 warmup steps before ablation eval.")
        var trainSteps: Int = 16

        @Option(name: .long, help: "Chess Lichess JSONL path.")
        var puzzlesPath: String = FileManager.default.homeDirectoryForCurrentUser
            .appending(path: ".basalt/puzzles/chess/chess_mate2to5_10k.jsonl").path

        mutating func run() async throws {
            let envName = env.lowercased()
            guard let teacherMode = SolverTeacherMode(rawValue: teacher.lowercased()) else {
                throw ValidationError("Invalid --teacher '\(teacher)'; expected oracle | none")
            }
            let setup = try Train.environmentSetup(env: envName)
            var modelCfg = SolverModelConfig(spec: setup.spec)
            modelCfg.latentDimensions = dim
            modelCfg.operatorDimensions = min(64, dim / 2)
            modelCfg.attentionHeads = max(1, min(8, dim / 16))
            try modelCfg.validate()

            let frozenCfg = modelCfg
            let epCount = episodes
            let warmup = trainSteps
            let chessPath = puzzlesPath
            try await GPULock.withLock {
                let rows = try await Self.runUnderLock(
                    envName: envName, modelCfg: frozenCfg,
                    teacherMode: teacherMode, episodes: epCount, trainSteps: warmup, puzzlesPath: chessPath)
                for r in rows {
                    print(String(
                        format: "ENV=%@ TEACHER=%@ VAR=%@ metric=%.3f elo=%.1f p=%.4f holm=%.4f totalFLOPs=%.1f searchFLOPs=%.1f envSteps=%.1f ms=%.2f",
                        r.environment, teacherMode.rawValue, r.variant.rawValue, r.primaryMetric, r.smoothedElo,
                        r.rawPValue, r.perDepthHolmP,
                        r.avgTotalFLOPsPerEpisode, r.avgSearchOnlyFLOPsPerEpisode, r.avgEnvStepsPerEpisode, r.avgMsPerEpisode))
                }
            }
        }

        private static func runUnderLock(
            envName: String, modelCfg: SolverModelConfig,
            teacherMode: SolverTeacherMode, episodes: Int, trainSteps: Int, puzzlesPath: String
        ) async throws -> [AblationMetricsRow] {
            let setup = try Train.environmentSetup(env: envName)
            let actorA = SolverLatentActor(modelConfig: modelCfg, seed: 1)
            let actorB = SolverLatentActor(modelConfig: modelCfg, seed: 2)
            var setupRNG = EnvRNG(seed: 42)
            let trajs = Train.sampleTrajectories(env: envName, count: 64, puzzlesPath: puzzlesPath, rng: &setupRNG)
            if trainSteps > 0, let pool = TrajectoryPool(trajs) {
                await warmupActor(actor: actorA, pool: pool, modelCfg: modelCfg, goalTokens: setup.goalTokens, mode: teacherMode, steps: trainSteps)
            }
            let variants: [SolverAblationVariant] = [.full, .fixedDepth1, .fixedDepth8, .fixedDepth32, .noMSub, .noMotivation, .noPredictor]
            var rows: [AblationMetricsRow] = []
            if envName == "checkers" {
                let ballots = Array(CheckersBallots.standard156().prefix(max(1, min(156, episodes))))
                for v in variants {
                    rows.append(try await SolverAblationRunner.evaluateCheckersBallots(actor: actorA, opponentActor: actorB, variant: v, ballots: ballots))
                }
            } else if envName == "chess" {
                let puzzles = loadChessPositions(path: puzzlesPath, limit: max(1, episodes))
                for v in variants {
                    rows.append(try await SolverAblationRunner.evaluateChessPuzzles(actor: actorA, opponentActor: actorB, variant: v, puzzles: puzzles))
                }
            } else {
                var rng = EnvRNG(seed: 77)
                let positions = (0 ..< max(1, episodes)).map { i in
                    let depth = 1 + (i % 5)
                    return (start: RubikCube.scramble(depth: depth, using: &rng).0, distance: depth)
                }
                for v in variants {
                    rows.append(try await SolverAblationRunner.evaluateRubik(actor: actorA, variant: v, positions: positions))
                }
            }
            await actorA.releaseResources()
            await actorB.releaseResources()
            return SolverAblationRunner.applySignificance(rows)
        }

        static func warmupActor(
            actor: SolverLatentActor, pool: TrajectoryPool, modelCfg: SolverModelConfig,
            goalTokens: [UInt8], mode: SolverTeacherMode, steps: Int
        ) async {
            var rng = EnvRNG(seed: 19)
            guard let b0 = pool.sample(batchSize: 16, horizon: 1, terminalFraction: 0.25, using: &rng) else { return }
            let obs = DualLatentBatchTensors(b0).tokens[0..., 0, 0...]
            let goal = MLXArray(goalTokens.map(Int32.init)).reshaped(1, goalTokens.count)
            let legalMask = MLXArray.ones([16, modelCfg.actionCount], dtype: .bool)
            var piTargetData = [Float](repeating: 0, count: 16 * modelCfg.actionCount)
            for row in 0 ..< 16 {
                let act = mode == .oracle ? Int(b0.actions[row]) : (row % modelCfg.actionCount)
                piTargetData[row * modelCfg.actionCount + max(0, min(modelCfg.actionCount - 1, act))] = 1.0
            }
            let dTarget = MLXArray(Array(repeating: Float(mode == .oracle ? 2.0 : 8.0), count: 16))
            let batch = PhaseTwoBatch(
                observations: PhaseTwoObservations(obsTokens: obs, hindsightTokens: obs, goalTokens: goal),
                legalMaskTensor: legalMask,
                policyTargets: MLXArray(piTargetData).reshaped(16, modelCfg.actionCount),
                targets: PhaseTwoTargets(value: MLXArray(Array(repeating: Float(mode == .oracle ? 1.0 : 0.0), count: 16)), dWin: dTarget, dLoss: dTarget),
                masks: PhaseTwoMasks(
                    hindsightActive: MLXArray(Array(repeating: true, count: 16)),
                    shiftMask: MLXArray(Array(repeating: Float(0.5), count: 16)),
                    motivation: MLXArray(Array(repeating: Float(0.5), count: 16 * 3)).reshaped(16, 3)))
            await actor.runPhaseTwoWarmup(batch: batch, mode: mode, steps: steps)
        }

        static func loadChessPositions(path: String, limit: Int) -> [Chess] {
            guard let raw = try? String(contentsOfFile: path, encoding: .utf8) else { return [Chess()] }
            struct Row: Decodable { let fen: String }
            let dec = JSONDecoder()
            let parsed = raw.split(separator: "\n").compactMap { line -> Chess? in
                guard let d = line.data(using: .utf8), let row = try? dec.decode(Row.self, from: d) else { return nil }
                return try? Chess(fen: row.fen)
            }
            return parsed.isEmpty ? [Chess()] : Array(parsed.prefix(limit))
        }
    }
}

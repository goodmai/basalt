import BasaltEnvs
import BasaltSolver
import Foundation
import MLX

extension SolverLatentActor {
    struct TreeSearchInput {
        let model: SolverSystemTwoModel
        let bankS: OnlineSphericalEMeansBank
        let bankO: OnlineSphericalEMeansBank
        let zSub: MLXArray
        let globalRaw: MLXArray
        let motivation: MotivationOutput
        let options: SearchStepOptions
    }

    func executeTreeSearch<Environment: TaskEnvironment>(
        state: Environment,
        rootEval: RootNodeEval,
        sims: Int,
        input: TreeSearchInput,
        rng: inout EnvRNG
    ) -> (action: Int, pruned: Int, envSteps: Int, envCopies: Int, visits: [Int: Int], timedOut: Bool) {
        var tree = ProtocolTree(rootState: state, config: ProtocolTreeConfig(vPrune: input.options.vPrune))
        let curSub = self.subgoalVector ?? input.zSub
        var slotMap: [Int: MLXArray] = [0: rootEval.zRoot]
        tree.stepSelectedPath(path: [0], evaluation: .init(
            value: rootEval.value, dWin: rootEval.dWin, dLoss: rootEval.dLoss,
            curiosity: input.motivation.curiosity, priors: rootEval.priors))
        let motVec = MLXArray([input.motivation.focus, input.motivation.curiosity, input.motivation.shift]).reshaped(1, 3)
        let ctx = EvalContext(model: input.model, bankS: input.bankS, bankO: input.bankO, zSub: curSub, globalRaw: input.globalRaw)
        var timedOut = false
        for _ in 0 ..< sims where !tree.allRootChildrenDead {
            if let deadline = input.options.moveDeadline, ContinuousClock.now >= deadline {
                timedOut = true
                break
            }
            expandSingleSimulation(
                tree: &tree, slotMap: &slotMap, ctx: ctx, focus: input.motivation.focus, motVec: motVec,
                useEncoderInsteadOfPredictor: input.options.useEncoderInsteadOfPredictor)
        }
        let bestAction = tree.bestRootAction(temperature: input.options.temperature, using: &rng)
            ?? (state.legalMask.action(atRank: 0) ?? 0)
        var visits: [Int: Int] = [:]
        for cIdx in tree.nodes[0].childIndices {
            visits[tree.nodes[cIdx].action] = tree.nodes[cIdx].visits
        }
        return (bestAction, tree.prunedLeavesCount, tree.envStepCount, tree.envCopyCount, visits, timedOut)
    }
}

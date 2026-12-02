import BasaltEnvs
import BasaltSolver
import Foundation
import MLX

extension SolverLatentActor {
    struct RootNodeEval {
        let zRoot: MLXArray
        let value: Float
        let dWin: Float
        let dLoss: Float
        let normEntropy: Float
        let novelty: Float
        let priors: [Int: Float]
    }

    struct EvalContext {
        let model: SolverSystemTwoModel
        let bankS: OnlineSphericalEMeansBank
        let bankO: OnlineSphericalEMeansBank
        let zSub: MLXArray
        let globalRaw: MLXArray
    }

    func evaluateRootNode<Environment: TaskEnvironment>(
        state: Environment,
        motivation: MotivationOutput,
        ctx: EvalContext
    ) throws -> RootNodeEval {
        let rootTokens = MLXArray(state.observation.map(Int32.init)).reshaped(1, Environment.spec.observationLength)
        let zRoot = stopGradient(ctx.model.phase1.emaCondEncoder(rootTokens))
        let motVec = MLXArray([motivation.focus, motivation.curiosity, motivation.shift]).reshaped(1, 3)
        let rootOut = ctx.model.forwardStep(
            input: SystemTwoInput(zCond: zRoot, zSub: ctx.zSub, z0Goal: ctx.globalRaw, motivation: motVec),
            bankS: ctx.bankS, bankO: ctx.bankO, subgoalActive: motivation.shift > 0.5)
        if motivation.shift > 0.5 {
            self.subgoalVector = stopGradient(rootOut.updatedSubgoal)
        } else if motivation.resetToGlobalGoal {
            self.subgoalVector = globalGoalCond
        }
        let decoded = try ctx.model.decodePolicy(operatorVector: rootOut.operatorVector, legalMasks: [state.legalMask])
        let probs = decoded.probs[0].asArray(Float.self)
        var priors: [Int: Float] = [:]
        state.legalMask.forEach { a in priors[a] = probs[a] }
        let normEnt = Float(rootOut.router.entropy[0].item(Double.self))
            / max(1e-6, Float(log(Double(max(2, ctx.model.router.expertCount)))))
        let novelty = ctx.bankS.assign(stopGradient(rootOut.delta)).novelty[0].item(Float.self)
        return RootNodeEval(
            zRoot: zRoot, value: rootOut.value[0].item(Float.self),
            dWin: rootOut.dWin[0].item(Float.self), dLoss: rootOut.dLoss[0].item(Float.self),
            normEntropy: normEnt, novelty: novelty, priors: priors)
    }

    func expandSingleSimulation<Environment: TaskEnvironment>(
        tree: inout ProtocolTree<Environment>,
        slotMap: inout [Int: MLXArray],
        ctx: EvalContext,
        focus: Float,
        motVec: MLXArray,
        useEncoderInsteadOfPredictor: Bool
    ) {
        let path = tree.selectLeafPath(focus: focus)
        guard let leafIdx = path.last else { return }
        let leaf = tree.nodes[leafIdx]
        if leaf.status == .terminal {
            tree.stepSelectedPath(path: path, evaluation: .init(value: leaf.value, dWin: 0, dLoss: 0, curiosity: 0, priors: [:]))
            return
        }
        let zParent = slotMap[leaf.parentIndex] ?? (slotMap[0] ?? ctx.zSub)
        let actArr = MLXArray([Int32(leaf.action)])
        let zLeaf: MLXArray
        if useEncoderInsteadOfPredictor {
            let obsArr = MLXArray(leaf.state.observation.map(Int32.init)).reshaped(1, Environment.spec.observationLength)
            zLeaf = stopGradient(ctx.model.phase1.emaCondEncoder(obsArr))
        } else {
            let uHat = stopGradient(ctx.model.phase1.actionEncoder.encodeSingle(z: zParent, actions: actArr))
            zLeaf = stopGradient(ctx.model.phase1.predictor.step(z: zParent, operatorVector: uHat))
        }
        slotMap[leafIdx] = zLeaf
        let leafOut = ctx.model.forwardStep(
            input: SystemTwoInput(zCond: zLeaf, zSub: ctx.zSub, z0Goal: ctx.globalRaw, motivation: motVec),
            bankS: ctx.bankS, bankO: ctx.bankO, subgoalActive: false)
        let leafMask = leaf.state.legalMask
        var priors: [Int: Float] = [:]
        if !leafMask.isEmpty, let lp = try? ctx.model.decodePolicy(operatorVector: leafOut.operatorVector, legalMasks: [leafMask]).probs[0].asArray(Float.self) {
            leafMask.forEach { a in priors[a] = lp[a] }
        }
        let leafNov = ctx.bankS.assign(stopGradient(leafOut.delta)).novelty[0].item(Float.self)
        tree.stepSelectedPath(path: path, evaluation: .init(
            value: leafOut.value[0].item(Float.self),
            dWin: leafOut.dWin[0].item(Float.self),
            dLoss: leafOut.dLoss[0].item(Float.self),
            curiosity: leafNov,
            priors: priors))
    }

    func selectActionFromPriors(
        _ priors: [Int: Float],
        legalMask: ActionMask,
        temperature: Float,
        using rng: inout EnvRNG
    ) -> Int {
        guard !priors.isEmpty else { return legalMask.action(atRank: 0) ?? 0 }
        let sorted = priors.sorted { $0.key < $1.key }
        if temperature > 1e-6 {
            let weights = sorted.map { pow(Double(max(1e-9, $0.value)), 1.0 / Double(temperature)) }
            let total = weights.reduce(0, +)
            var pick = Double.random(in: 0 ..< max(1e-9, total), using: &rng)
            for (idx, w) in weights.enumerated() {
                pick -= w
                if pick <= 0 { return sorted[idx].key }
            }
            return sorted.last?.key ?? (legalMask.action(atRank: 0) ?? 0)
        }
        return sorted.max { $0.value < $1.value }?.key ?? (legalMask.action(atRank: 0) ?? 0)
    }
}

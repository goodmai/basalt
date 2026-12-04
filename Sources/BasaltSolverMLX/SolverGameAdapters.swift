import BasaltEnvs
import BasaltSolver
import Foundation
import MLX
import MLXNN
import MLXOptimizers

public enum SolverAdapterVariant: String, Sendable, Codable, Equatable {
    case lora
    case dora
}

public struct SolverAdapterConfig: Sendable, Codable, Equatable {
    public let gameId: String
    public let variant: SolverAdapterVariant
    public let rank: Int
    public let alpha: Float
    public let localActionCount: Int
    public let unifiedActionOffset: Int

    public var scale: Float { alpha / Float(max(1, rank)) }

    public init(
        gameId: String,
        variant: SolverAdapterVariant = .dora,
        rank: Int = 8,
        alpha: Float = 16.0,
        localActionCount: Int,
        unifiedActionOffset: Int = 0
    ) {
        self.gameId = gameId
        self.variant = variant
        self.rank = max(8, min(16, rank))
        self.alpha = alpha
        self.localActionCount = max(1, min(UnifiedSolverToken.actionCount, localActionCount))
        let maxOffset = max(0, UnifiedSolverToken.actionCount - self.localActionCount)
        self.unifiedActionOffset = max(0, min(maxOffset, unifiedActionOffset))
    }
}

public final class SolverLoRADoRALinear: Module {
    public let baseWeight: MLXArray
    public let baseBias: MLXArray?
    public let variant: SolverAdapterVariant
    public let scale: Float

    @ModuleInfo(key: "lora_a") public var loraA: Linear
    @ModuleInfo(key: "lora_b") public var loraB: Linear
    @ParameterInfo(key: "dora_m") public var doraMagnitude: MLXArray

    public init(base: Linear, variant: SolverAdapterVariant = .dora, rank: Int = 8, alpha: Float = 16.0) {
        let clampedRank = max(8, min(16, rank))
        let w = stopGradient(base.weight.asType(.float32))
        let outDim = w.dim(0)
        let inDim = w.dim(1)
        self.baseWeight = w
        self.baseBias = base.bias.map { stopGradient($0.asType(.float32)) }
        self.variant = variant
        self.scale = alpha / Float(clampedRank)
        _loraA.wrappedValue = Linear(inDim, clampedRank, bias: false)
        let bLayer = Linear(clampedRank, outDim, bias: false)
        bLayer.update(parameters: ModuleParameters.unflattened([
            ("weight", MLXArray.zeros([outDim, clampedRank], dtype: .float32))
        ]))
        _loraB.wrappedValue = bLayer
        let rowNorms = MLX.sqrt(MLX.maximum(MLX.sum(w * w, axis: -1), MLXArray(Float(1e-12))))
        _doraMagnitude.wrappedValue = rowNorms
        super.init()
    }

    public func callAsFunction(_ x: MLXArray) -> MLXArray {
        let xf = x.asType(.float32)
        let out: MLXArray
        switch variant {
        case .lora:
            let baseOut = matmul(xf, baseWeight.swappedAxes(-1, -2))
            let adapterOut = loraB(loraA(xf)) * MLXArray(scale)
            out = baseOut + adapterOut
        case .dora:
            let deltaW = matmul(loraB.weight.asType(.float32), loraA.weight.asType(.float32)) * MLXArray(scale)
            let combined = baseWeight + deltaW
            let norms = MLX.sqrt(MLX.maximum(MLX.sum(combined * combined, axis: -1, keepDims: true), MLXArray(Float(1e-12))))
            let directed = (combined / norms) * doraMagnitude.expandedDimensions(axis: -1)
            out = matmul(xf, directed.swappedAxes(-1, -2))
        }
        return baseBias.map { out + $0 } ?? out
    }
}

public final class GameActionMaskAdapter: Module {
    public let mapping: GameActionSpaceMapping
    public let totalActionCount: Int
    public let scale: Float

    @ModuleInfo(key: "down") public var down: Linear
    @ModuleInfo(key: "up") public var up: Linear

    public init(operatorDimensions: Int, config: SolverAdapterConfig) {
        self.mapping = GameActionSpaceMapping(
            localActionCount: config.localActionCount,
            unifiedActionOffset: config.unifiedActionOffset)
        self.totalActionCount = UnifiedSolverToken.actionCount
        self.scale = config.scale
        _down.wrappedValue = Linear(operatorDimensions, config.rank, bias: false)
        _up.wrappedValue = Linear(config.rank, mapping.localActionCount, bias: true)
        super.init()
    }

    public func localLogits(operatorVector: MLXArray, legalLocalActions: [Int]) -> MLXArray {
        let raw = up(silu(down(operatorVector.asType(.float32)))) * MLXArray(scale)
        let b = operatorVector.dim(0)
        var mask = [Bool](repeating: false, count: b * mapping.localActionCount)
        for row in 0 ..< b {
            for act in legalLocalActions where act >= 0 && act < mapping.localActionCount {
                mask[row * mapping.localActionCount + act] = true
            }
        }
        let boolTensor = MLXArray(mask).reshaped(b, mapping.localActionCount)
        return MLX.where(boolTensor, raw, MLXArray(-Float.infinity, dtype: .float32))
    }

    public func trainStep(
        operatorVector: MLXArray,
        legalLocalActions: [Int],
        targetLocalActions: MLXArray,
        optimizer: AdamW
    ) -> Float {
        let frozenOp = stopGradient(operatorVector)
        let vg = valueAndGrad(model: self) { mod, _ -> [MLXArray] in
            let logits = mod.localLogits(operatorVector: frozenOp, legalLocalActions: legalLocalActions)
            return [MLX.mean(crossEntropy(logits: logits, targets: targetLocalActions, reduction: .none))]
        }
        let (vals, grads) = vg(self, [])
        optimizer.update(model: self, gradients: grads)
        eval(vals, parameters())
        return vals[0].item(Float.self)
    }
}

public final class FrozenBackboneGameAdapter: Module {
    public let config: SolverAdapterConfig
    @ModuleInfo(key: "trunk_adapter") public var trunkAdapter: SolverLoRADoRALinear
    @ModuleInfo(key: "action_mask_adapter") public var actionMaskAdapter: GameActionMaskAdapter

    public init(backbone: SolverSystemTwoModel, config: SolverAdapterConfig) {
        backbone.freeze()
        self.config = config
        _trunkAdapter.wrappedValue = SolverLoRADoRALinear(
            base: backbone.goalProjector,
            variant: config.variant,
            rank: config.rank,
            alpha: config.alpha)
        _actionMaskAdapter.wrappedValue = GameActionMaskAdapter(
            operatorDimensions: backbone.phase1.config.operatorDimensions,
            config: config)
        super.init()
    }

    public func trainAdaptationStep(
        latentGoal: MLXArray,
        operatorVector: MLXArray,
        legalLocalActions: [Int],
        targetLocalActions: MLXArray,
        optimizer: AdamW
    ) -> Float {
        let stoppedGoal = stopGradient(latentGoal)
        let stoppedOp = stopGradient(operatorVector)
        let vg = valueAndGrad(model: self) { mod, _ -> [MLXArray] in
            let goalOut = mod.trunkAdapter(stoppedGoal)
            let reg = MLX.mean((goalOut - stoppedGoal).square()) * MLXArray(Float(0.05))
            let logits = mod.actionMaskAdapter.localLogits(operatorVector: stoppedOp, legalLocalActions: legalLocalActions)
            let ce = MLX.mean(crossEntropy(logits: logits, targets: targetLocalActions, reduction: .none))
            return [ce + reg]
        }
        let (vals, grads) = vg(self, [])
        optimizer.update(model: self, gradients: grads)
        eval(vals, parameters())
        return vals[0].item(Float.self)
    }
}

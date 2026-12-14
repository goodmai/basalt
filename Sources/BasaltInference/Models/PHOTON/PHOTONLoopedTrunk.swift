import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

public struct PHOTONLoopedExecutionResult {
    public let hiddenStates: MLXArray
    public let executedLoops: Int
    public let stoppingResiduals: [Float]
    public let stoppedEarly: Bool
}

public final class PHOTONLoopAdaLN: Module {
    public let hiddenDim: Int
    public let maxLoops: Int
    public let adalnRank: Int
    public let eps: Float

    @ModuleInfo(key: "e_loop") var loopEmbeddings: Embedding
    @ModuleInfo(key: "down_proj") var downProj: Linear
    @ModuleInfo(key: "up_proj") var upProj: Linear
    @ModuleInfo(key: "norm") var norm: RMSNorm

    public init(
        hiddenDim: Int,
        maxLoops: Int,
        adalnRank: Int,
        rmsNormEps: Float = 1e-5
    ) {
        self.hiddenDim = hiddenDim
        self.maxLoops = maxLoops
        self.adalnRank = adalnRank
        self.eps = rmsNormEps
        self._loopEmbeddings.wrappedValue = Embedding(embeddingCount: maxLoops, dimensions: hiddenDim)
        self._downProj.wrappedValue = Linear(hiddenDim, adalnRank, bias: false)
        self._upProj.wrappedValue = Linear(adalnRank, 3 * hiddenDim, bias: true)
        self._norm.wrappedValue = RMSNorm(dimensions: hiddenDim, eps: rmsNormEps)
    }

    public func gates(
        loopIndex: Int,
        dtype: DType
    ) -> (shift: MLXArray, scale: MLXArray, gate: MLXArray) {
        let clamped = Swift.max(0, Swift.min(maxLoops - 1, loopIndex))
        let emb = loopEmbeddings(MLXArray([Int32(clamped)]))
        let weightDType = downProj.weight.dtype.isFloatingPoint ? downProj.weight.dtype : dtype
        let embCast = emb.dtype == weightDType ? emb : emb.asType(weightDType)
        let projected = upProj(silu(downProj(embCast)))
            .reshaped(1, 1, 3 * hiddenDim)
            .asType(dtype)
        let parts = projected.split(parts: 3, axis: -1)
        let gate = 0.5 + 0.5 * tanh(parts[2])
        return (parts[0], parts[1], gate)
    }

    public func modulate(
        _ x: MLXArray,
        gates: (shift: MLXArray, scale: MLXArray, gate: MLXArray)
    ) -> MLXArray {
        norm(x) * (1.0 + gates.scale) + gates.shift
    }

    public func modulate(_ x: MLXArray, loopIndex: Int) -> MLXArray {
        modulate(x, gates: gates(loopIndex: loopIndex, dtype: x.dtype))
    }

    public func callAsFunction(_ x: MLXArray, loopIndex: Int) -> MLXArray {
        modulate(x, loopIndex: loopIndex)
    }
}

public final class PHOTONBlockAttnRes: Module {
    public let hiddenDim: Int
    public let eps: Float

    @ModuleInfo(key: "key_norm") var keyNorm: RMSNorm
    @ParameterInfo(key: "query") var query: MLXArray

    public init(hiddenDim: Int, rmsNormEps: Float = 1e-5) {
        self.hiddenDim = hiddenDim
        self.eps = rmsNormEps
        self._keyNorm.wrappedValue = RMSNorm(dimensions: hiddenDim, eps: rmsNormEps)
        self._query.wrappedValue = MLXRandom.normal([hiddenDim]) * 0.02
    }

    public func callAsFunction(_ states: [MLXArray]) -> MLXArray {
        precondition(!states.isEmpty, "PHOTONBlockAttnRes requires at least one state tensor")
        if states.count == 1 {
            return states[0]
        }
        let values = stacked(states, axis: -2)
        let keys = keyNorm(values)
        let qShape = Array(repeating: 1, count: values.ndim - 1) + [hiddenDim]
        let q = query.asType(keys.dtype).reshaped(qShape)
        let scale = Float(1.0 / Double(hiddenDim).squareRoot())
        let logits = (keys * q).sum(axis: -1, keepDims: true) * scale
        let weights = softmax(logits.asType(.float32), axis: -2, precise: true).asType(values.dtype)
        return (values * weights).sum(axis: -2)
    }
}

public final class LoopedPHOTONExecutor: Module {
    public let configuration: PHOTONLoopedConfiguration
    public let eps: Float

    @ModuleInfo(key: "loop_adaln") public var loopAdaLN: PHOTONLoopAdaLN
    @ModuleInfo(key: "block_attn_res") public var blockAttnRes: PHOTONBlockAttnRes?
    @ModuleInfo(key: "trunk") var trunk: PHOTONCausalContextEncoder

    public init(
        configuration: PHOTONLoopedConfiguration,
        eps: Float = 1e-6
    ) throws(BasaltError) {
        guard eps.isFinite, eps > 0 else {
            throw .modelConfigurationInvalid(
                path: configuration.base.modelType,
                reason: "photon looped trunk eps (\(eps)) must be finite and > 0"
            )
        }
        let validated = try configuration.validated()
        self.configuration = validated
        self.eps = eps
        let hiddenDim = validated.base.hiddenDim
        let topLevelIdx = validated.base.levels - 1
        self._loopAdaLN.wrappedValue = PHOTONLoopAdaLN(
            hiddenDim: hiddenDim,
            maxLoops: validated.loopSpec.maxLoops,
            adalnRank: validated.loopSpec.adalnRank,
            rmsNormEps: validated.base.rmsNormEps
        )
        self._blockAttnRes.wrappedValue = validated.loopSpec.useBlockAttnRes
            ? PHOTONBlockAttnRes(hiddenDim: hiddenDim, rmsNormEps: validated.base.rmsNormEps)
            : nil
        self._trunk.wrappedValue = PHOTONCausalContextEncoder(
            validated.base,
            moeSpec: validated.base.moeSpec(at: topLevelIdx)
        )
    }

    public func callAsFunction(_ latents: MLXArray) -> MLXArray {
        execute(latents).hiddenStates
    }

    public func execute(_ latents: MLXArray) -> PHOTONLoopedExecutionResult {
        execute(latents) { conditioned, _ in
            trunk(conditioned, caches: nil)
        }
    }

    public func execute(
        _ latents: MLXArray,
        trunkPass: (MLXArray, Int) -> MLXArray
    ) -> PHOTONLoopedExecutionResult {
        guard latents.dim(1) > 0 else {
            return PHOTONLoopedExecutionResult(
                hiddenStates: latents,
                executedLoops: 0,
                stoppingResiduals: [],
                stoppedEarly: false
            )
        }
        let maxLoops = configuration.loopSpec.maxLoops
        let threshold = configuration.loopSpec.earlyExitThreshold
        var current = latents
        var stateHistory: [MLXArray] = [latents]
        var residualScalars: [MLXArray] = []
        var evaluatedResiduals: [Float] = []
        var stoppedEarly = false

        for loopIndex in 0 ..< maxLoops {
            let blockInput: MLXArray = if let blockAttnRes {
                blockAttnRes(stateHistory)
            } else {
                current
            }
            let stepGates = loopAdaLN.gates(loopIndex: loopIndex, dtype: blockInput.dtype)
            let conditioned = loopAdaLN.modulate(blockInput, gates: stepGates)
            let nextState = current + stepGates.gate * trunkPass(conditioned, loopIndex)
            let relResidual = Self.relativeResidualNorm(current: nextState, previous: current, eps: eps)
            current = nextState
            stateHistory.append(nextState)

            if threshold > 0, loopIndex + 1 < maxLoops {
                eval(relResidual)
                let scalar = relResidual.item(Float.self)
                evaluatedResiduals.append(scalar)
                if scalar < threshold {
                    stoppedEarly = true
                    break
                }
            } else {
                residualScalars.append(relResidual)
            }
        }

        if !residualScalars.isEmpty {
            eval(residualScalars)
            for scalarArray in residualScalars {
                evaluatedResiduals.append(scalarArray.item(Float.self))
            }
        }

        return PHOTONLoopedExecutionResult(
            hiddenStates: current,
            executedLoops: evaluatedResiduals.count,
            stoppingResiduals: evaluatedResiduals,
            stoppedEarly: stoppedEarly
        )
    }

    public static func relativeResidualNorm(
        current: MLXArray,
        previous: MLXArray,
        eps: Float = 1e-6
    ) -> MLXArray {
        let diff = (current - previous).asType(.float32)
        let curr = current.asType(.float32)
        let diffNorm = sqrt(sum(square(diff)))
        let currNorm = MLX.maximum(sqrt(sum(square(curr))), MLXArray(eps))
        return diffNorm / currNorm
    }
}

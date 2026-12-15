import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

package enum GigaChat4Router {
    package struct Config: Sendable, Equatable {
        package let topK: Int
        package let nGroup: Int
        package let topkGroup: Int
        package let normTopkProb: Bool
        package let routedScalingFactor: Float
        package let scoringFunc: String

        package init(_ config: GigaChat4Configuration) {
            self.topK = config.numExpertsPerTok
            self.nGroup = config.nGroup ?? 1
            self.topkGroup = config.topkGroup ?? 1
            self.normTopkProb = config.normTopkProb
            self.routedScalingFactor = config.routedScalingFactor
            self.scoringFunc = config.scoringFunc
        }
    }

    package static func route(
        logits: MLXArray,
        selectionLogits: MLXArray? = nil,
        expertBias: MLXArray?,
        config: Config,
        expertMask: MLXArray? = nil
    ) -> FusedMoERouterOutput {
        let k = min(max(1, config.topK), max(1, logits.dim(-1)))
        if selectionLogits == nil,
           config.scoringFunc == "softmax",
           expertBias == nil,
           expertMask == nil,
           config.nGroup <= 1 || config.nGroup <= config.topkGroup,
           FusedMoERouterKernel.supports(logits, k: k)
        {
            return FusedMoERouterKernel.routeScaledSoftmax(
                logits, k: k, normTopkProb: config.normTopkProb, scale: config.routedScalingFactor
            )
        }
        let z = logits.asType(.float32)
        var safeZ = MLX.where(isNaN(z), MLXArray(-Float.infinity, dtype: .float32), z)
        let sel = (selectionLogits ?? logits).asType(.float32)
        let safeSel = MLX.where(isNaN(sel), MLXArray(-Float.infinity, dtype: .float32), sel)
        if config.scoringFunc == "softmax" {
            if let expertMask {
                safeZ = MLX.where(expertMask .> 0, safeZ, MLXArray(-Float.infinity, dtype: .float32))
            }
            let scores = FusedMoERouterKernel.safeSoftmax(safeZ)
            let choiceScores = selectionLogits == nil ? nil : FusedMoERouterKernel.safeSoftmax(safeSel)
            return selectTopK(
                scores: scores,
                choiceScores: choiceScores,
                expertBias: expertBias,
                config: config,
                k: k,
                expertMask: expertMask
            )
        }
        let scores = sigmoid(safeZ)
        let choiceScores = selectionLogits == nil ? nil : sigmoid(safeSel)
        return selectTopK(
            scores: scores,
            choiceScores: choiceScores,
            expertBias: expertBias,
            config: config,
            k: k,
            expertMask: expertMask
        )
    }

    private static func selectTopK(
        scores rawScores: MLXArray,
        choiceScores: MLXArray? = nil,
        expertBias: MLXArray?,
        config: Config,
        k: Int,
        expertMask: MLXArray?
    ) -> FusedMoERouterOutput {
        var scores = rawScores
        var choice = choiceScores ?? rawScores
        if let expertBias {
            choice = choice + sanitizedBias(expertBias)
        }
        if let expertMask {
            let keep = expertMask .> 0
            scores = MLX.where(keep, scores, MLXArray(Float(0), dtype: .float32))
            choice = MLX.where(keep, choice, MLXArray(-Float.infinity, dtype: .float32))
        }
        if config.nGroup > 1, config.nGroup > config.topkGroup {
            choice = maskInactiveGroups(choice, nGroup: config.nGroup, topkGroup: config.topkGroup)
        }
        let indices = stopGradient(argSort(-choice, axis: -1)[.ellipsis, ..<k]).asType(.int32)
        var selected = takeAlong(scores, indices, axis: -1)
        if config.normTopkProb {
            let denom = selected.sum(axis: -1, keepDims: true) + MLXArray(Float(1e-20), dtype: .float32)
            selected = selected / denom
        }
        let weighted = config.routedScalingFactor == 1.0 ? selected : (selected * config.routedScalingFactor)
        return FusedMoERouterOutput(indices: indices, weights: weighted)
    }

    private static func maskInactiveGroups(_ choice: MLXArray, nGroup: Int, topkGroup: Int) -> MLXArray {
        let experts = choice.dim(-1)
        let perGroup = experts / max(1, nGroup)
        let prefix = Array(choice.shape.dropLast())
        let grouped = choice.reshaped(prefix + [nGroup, perGroup])
        let groupScores = MLX.top(grouped, k: min(2, perGroup), axis: -1).sum(axis: -1, keepDims: true)
        let dropCount = nGroup - topkGroup
        let dropIdx = stopGradient(argPartition(groupScores, kth: dropCount - 1, axis: -2)[.ellipsis, ..<dropCount, 0...])
        let expandedDrop = broadcast(dropIdx, to: prefix + [dropCount, perGroup])
        let masked = putAlong(grouped, expandedDrop, values: MLXArray(-Float.infinity, dtype: grouped.dtype), axis: -2)
        return masked.reshaped(choice.shape)
    }

    private static func sanitizedBias(_ expertBias: MLXArray) -> MLXArray {
        let bias = expertBias.asType(.float32)
        return MLX.where(isFinite(bias), bias, MLXArray(Float(0), dtype: .float32))
    }
}

package final class GigaChat4MoEGate: Module {
    let routerConfig: GigaChat4Router.Config
    package var cacheSteeringHook: (() -> (mask: MLXArray, steering: ExpertRouteSteering)?)?

    @ParameterInfo(key: "weight") var weight: MLXArray
    @ParameterInfo(key: "e_score_correction_bias") var eScoreCorrectionBias: MLXArray?

    package init(_ config: GigaChat4Configuration) {
        self.routerConfig = GigaChat4Router.Config(config)
        self._weight.wrappedValue = MLXRandom.normal([config.nRoutedExperts, config.hiddenSize], dtype: .float32) * Float(0.02)
        if config.usesExpertBias {
            self._eScoreCorrectionBias.wrappedValue = MLXArray.zeros([config.nRoutedExperts], dtype: .float32)
        }
    }

    package func callAsFunction(
        _ x: MLXArray,
        layerIdx: Int = 0,
        probe: (any ForwardProbe)? = nil
    ) -> FusedMoERouterOutput {
        let rawLogits = matmul(x.asType(.float32), weight.asType(.float32).T)
        probe?.routerLogits(layer: layerIdx, rawLogits)
        let steeredLogits = cacheSteeringHook?().flatMap {
            $0.steering.isActive
                ? CacheAwareLogitTransform.apply(rawLogits: rawLogits, warmMask: $0.mask, steering: $0.steering)
                : nil
        }
        let routed = GigaChat4Router.route(
            logits: rawLogits,
            selectionLogits: steeredLogits,
            expertBias: eScoreCorrectionBias,
            config: routerConfig,
            expertMask: probe?.expertMask(layer: layerIdx)
        )
        probe?.routerTopK(layer: layerIdx, indices: routed.indices, gates: routed.weights)
        return routed
    }
}

package final class GigaChat4SparseMoE: Module, UnaryLayer {
    let layerIdx: Int

    @ModuleInfo(key: "gate") var gate: GigaChat4MoEGate
    @ModuleInfo(key: "switch_mlp") var switchMLP: Module
    @ModuleInfo(key: "shared_experts") var sharedExperts: GigaChat4MLP?

    package init(_ config: GigaChat4Configuration, layerIdx: Int = 0) {
        self.layerIdx = layerIdx
        self._gate.wrappedValue = GigaChat4MoEGate(config)
        if config.swigluLimit > 0 {
            self._switchMLP.wrappedValue = GigaChat4ClampedSwitchGLU(
                inputDims: config.hiddenSize,
                hiddenDims: config.moeIntermediateSize,
                numExperts: config.nRoutedExperts,
                swigluLimit: config.swigluLimit
            )
        } else {
            self._switchMLP.wrappedValue = SwitchGLU(
                inputDims: config.hiddenSize,
                hiddenDims: config.moeIntermediateSize,
                numExperts: config.nRoutedExperts
            )
        }
        if config.nSharedExperts > 0 {
            self._sharedExperts.wrappedValue = GigaChat4MLP(
                hiddenSize: config.hiddenSize,
                intermediateSize: config.resolvedSharedExpertIntermediateSize,
                swigluLimit: config.swigluLimit
            )
        }
    }

    package func callAsFunction(_ x: MLXArray) -> MLXArray {
        callAsFunction(x, probe: nil)
    }

    package func callAsFunction(_ x: MLXArray, probe: (any ForwardProbe)?) -> MLXArray {
        let routed = gate(x, layerIdx: layerIdx, probe: probe)
        let expertOut: MLXArray
        if let clamped = switchMLP as? GigaChat4ClampedSwitchGLU {
            expertOut = clamped(x, routed.indices)
        } else if let stock = switchMLP as? SwitchGLU {
            expertOut = stock(x, routed.indices)
        } else {
            preconditionFailure("GigaChat4SparseMoE missing switch_mlp module")
        }
        var out = (expertOut.asType(.float32) * routed.weights.expandedDimensions(axis: -1))
            .sum(axis: -2)
            .asType(x.dtype)
        if let sharedExperts {
            out = out + sharedExperts(x)
        }
        return out
    }
}

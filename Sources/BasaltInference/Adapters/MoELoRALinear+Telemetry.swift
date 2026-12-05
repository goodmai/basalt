import Foundation
import MLX
import MLXNN
import BasaltCore

extension MoELoRAMath {
    static func moeLayers(in model: Module) -> [any MoELoRAAdapterLayer] {
        model.namedModules().compactMap { $0.1 as? any MoELoRAAdapterLayer }
    }

    static func withLoadBalanceCapture<R>(in model: Module, body: () -> R) -> (result: R, auxLoss: MLXArray) {
        let layers = moeLayers(in: model)
        guard !layers.isEmpty else { return (body(), MLXArray(Float(0))) }
        for layer in layers {
            layer.capturedLoadBalanceLosses = []
            layer.captureLoadBalance = true
        }
        defer {
            for layer in layers {
                layer.captureLoadBalance = false
                layer.capturedLoadBalanceLosses = []
            }
        }
        let result = body()
        let weightedTerms = layers.compactMap { layer -> MLXArray? in
            let weight = layer.moeConfig.loadBalanceWeight
            guard weight > 0, !layer.capturedLoadBalanceLosses.isEmpty else { return nil }
            return MLXArray(weight) * stacked(layer.capturedLoadBalanceLosses).mean()
        }
        guard !weightedTerms.isEmpty else { return (result, MLXArray(Float(0))) }
        return (result, stacked(weightedTerms).mean())
    }

    public static func collectRoutingSnapshot(in model: Module, running body: () -> Void) -> MoERoutingSnapshot {
        let layers = moeLayers(in: model)
        guard let numExperts = layers.first?.moeConfig.numExperts, numExperts > 0 else {
            body()
            return MoERoutingSnapshot.compute(expertCounts: [], probabilitySums: [], totalTokens: 0)
        }
        for layer in layers {
            layer.capturedRoutingWeights = []
            layer.captureRoutingStats = true
        }
        defer {
            for layer in layers {
                layer.captureRoutingStats = false
                layer.capturedRoutingWeights = []
            }
        }
        body()
        var counts = Array(repeating: 0, count: numExperts)
        var probSums = Array(repeating: 0.0, count: numExperts)
        var totalTokens = 0
        for layer in layers where layer.moeConfig.numExperts == numExperts {
            for tensor in layer.capturedRoutingWeights {
                let flat = tensor.asType(.float32).reshaped([-1, numExperts])
                eval(flat)
                let rows = flat.dim(0)
                let values = flat.asArray(Float.self)
                totalTokens += rows
                for r in 0 ..< rows {
                    let base = r * numExperts
                    for e in 0 ..< numExperts {
                        let v = Double(values[base + e])
                        if v > 0 { counts[e] += 1 }
                        probSums[e] += v
                    }
                }
            }
        }
        return MoERoutingSnapshot.compute(expertCounts: counts, probabilitySums: probSums, totalTokens: totalTokens)
    }
}

import MLX
import MLXNN
import Testing
@testable import BasaltInference

extension TinyModel {
    static func quantizeNVFP4Linears(in model: Module) {
        var updates: [(String, Module)] = []
        for (path, module) in model.namedModules() where !path.isEmpty {
            guard ObjectIdentifier(type(of: module)) == ObjectIdentifier(Linear.self),
                  let linear = module as? Linear,
                  linear.shape.1.isMultiple(of: 32),
                  path.hasPrefix("model.layers.") else { continue }
            let global = MLX.maximum(MLX.abs(linear.weight.asType(.float32)).max(), MLXArray(Float(1e-6)))
            let quantized = QuantizedLinear(
                weight: linear.weight, bias: linear.bias, groupSize: 16,
                bits: 4, mode: .nvfp4, globalScale: global
            )
            #expect(MLXInferenceEngine.restorable(quantized))
            updates.append((path, quantized))
        }
        PHMAdapterApplicator.updateLeafModules(in: model, updates: updates)
        MLXInferenceEngine.settle(model)
    }
}

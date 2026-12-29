import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

package enum HYV4FlashCheckpointQuant {
    package static func quantizeModel(
        _ model: HYV4FlashModel,
        groupSize: Int,
        bits: Int,
        mode: QuantizationMode
    ) -> Int {
        guard let spec = resolvedSpec(groupSize: groupSize, bits: bits, mode: mode) else {
            return 0
        }
        var updates: [(String, Module)] = []
        for (path, module) in model.leafModules().flattened() {
            guard !path.isEmpty,
                  !HYV4FlashConverterPolicyCore.isProtectedWeightKey(path),
                  let replacement = quantizedReplacement(
                      for: module,
                      groupSize: spec.groupSize,
                      bits: spec.bits,
                      mode: mode
                  )
            else {
                continue
            }
            updates.append((path, replacement))
        }
        guard !updates.isEmpty else { return 0 }
        FlintModel.applyLeafModuleUpdates(updates, in: model)
        eval(updates.flatMap { $0.1.parameters().flattened().map(\.1) })
        return updates.count
    }

    private static func resolvedSpec(
        groupSize: Int,
        bits: Int,
        mode: QuantizationMode
    ) -> (groupSize: Int, bits: Int)? {
        switch mode {
        case .affine:
            guard groupSize > 0, [2, 3, 4, 5, 6, 8].contains(bits) else { return nil }
            return (groupSize, bits)
        case .mxfp4:
            return (32, 4)
        case .mxfp8:
            return (32, 8)
        case .nvfp4:
            return (16, 4)
        }
    }

    private static func quantizedReplacement(
        for module: Module,
        groupSize: Int,
        bits: Int,
        mode: QuantizationMode
    ) -> Module? {
        guard !(module is any Quantized),
              !(module is NF4Linear),
              !(module is NF4SwitchLinear),
              !(module is MACaQQuantizedLinear),
              !(module is MACaQSwitchLinear)
        else {
            return nil
        }
        if type(of: module) == SwitchLinear.self, let switchLayer = module as? SwitchLinear {
            return quantizeSwitchLinear(switchLayer, groupSize: groupSize, bits: bits, mode: mode)
        }
        if type(of: module) == Linear.self, let linear = module as? Linear {
            return quantizeLinear(linear, groupSize: groupSize, bits: bits, mode: mode)
        }
        return nil
    }

    private static func quantizeLinear(
        _ linear: Linear,
        groupSize: Int,
        bits: Int,
        mode: QuantizationMode
    ) -> QuantizedLinear? {
        guard linear.weight.ndim == 2 else { return nil }
        let inDims = linear.weight.dim(1)
        guard inDims > 0, inDims.isMultiple(of: groupSize), (inDims * bits).isMultiple(of: 32) else {
            return nil
        }
        if mode == .nvfp4 {
            let (wq, scales, globalScale) = WeightConverter.quantizedNVFP4(linear.weight)
            let layer = QuantizedLinear(
                weight: wq,
                bias: linear.bias,
                scales: scales,
                biases: nil,
                groupSize: 16,
                bits: 4,
                mode: .nvfp4,
                globalScale: globalScale
            )
            layer.freeze()
            return layer
        }
        return QuantizedLinear(linear, groupSize: groupSize, bits: bits, mode: mode)
    }

    private static func quantizeSwitchLinear(
        _ switchLayer: SwitchLinear,
        groupSize: Int,
        bits: Int,
        mode: QuantizationMode
    ) -> QuantizedSwitchLinear? {
        let params = Dictionary(switchLayer.parameters().flattened(), uniquingKeysWith: { first, _ in first })
        guard let weight = params["weight"], weight.ndim == 3 else { return nil }
        let inDims = weight.dim(2)
        guard inDims > 0, inDims.isMultiple(of: groupSize), (inDims * bits).isMultiple(of: 32) else {
            return nil
        }
        if mode == .nvfp4 {
            let (wq, scales, globalScale) = WeightConverter.quantizedNVFP4(weight)
            return QuantizedSwitchLinear(
                weight: wq,
                scales: scales,
                biases: nil,
                bias: params["bias"],
                inputDims: inDims,
                outputDims: weight.dim(1),
                numExperts: weight.dim(0),
                groupSize: 16,
                bits: 4,
                mode: .nvfp4,
                globalScale: globalScale
            )
        }
        return QuantizedSwitchLinear(switchLayer, groupSize: groupSize, bits: bits, mode: mode)
    }
}

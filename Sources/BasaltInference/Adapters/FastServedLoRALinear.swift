import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

public final class FastServedLoRALinear: Linear, LoRALayer {
    public let scale: Float
    public let scaleBuffer: MLXArray
    public var loraEnabled: Bool = true
    @ParameterInfo(key: "lora_a") public var loraA: MLXArray
    @ParameterInfo(key: "lora_b") public var loraB: MLXArray

    public init(linear: Linear, loraA: MLXArray, loraB: MLXArray, scale: Float) {
        self.scale = scale
        self.scaleBuffer = MLXArray([scale], [1])
        self._loraA.wrappedValue = loraA
        self._loraB.wrappedValue = loraB
        super.init(weight: linear.weight, bias: linear.bias)
        train(linear.training)
        freeze()
    }

    public override func freeze(recursive: Bool = true, keys: [String]? = nil, strict: Bool = false) throws {
        let local = (keys ?? filterMap(filter: Self.filterLocalParameters).flattened().map(\.0))
            .filter { $0 != "lora_a" && $0 != "lora_b" }
        try super.freeze(recursive: recursive, keys: local, strict: strict)
    }

    public func fused() -> Module {
        let dtype = weight.dtype
        let scaledBT = (scale * loraB.T).asType(dtype)
        let aT = loraA.T.asType(dtype)
        return Linear(weight: weight + matmul(scaledBT, aT), bias: bias)
    }

    public override func callAsFunction(_ x: MLXArray) -> MLXArray {
        let baseInput = x.dtype == weight.dtype ? x : x.asType(weight.dtype)
        let y = super.callAsFunction(baseInput)
        guard loraEnabled else { return y }
        return FusedLoRADeltaKernel.apply(
            x: x, loraA: loraA, loraB: loraB, yBase: y, scaleBuffer: scaleBuffer
        )
    }
}

public struct FastServedLoRAContainer: ModelAdapter, Sendable {
    public let base: LoRAContainer

    public var configuration: LoRAConfiguration { base.configuration }

    public init(wrapping base: LoRAContainer) {
        self.base = base
    }

    public static func canWrap(_ container: LoRAContainer, in model: Module) -> Bool {
        let params = container.configuration.loraParameters
        guard container.configuration.fineTuneType == .lora,
              params.rank > 0,
              params.rank <= FusedLoRADeltaKernel.maxFusedRank,
              params.scale.isFinite,
              !ExtendedLoRAContainer.needsExtendedWrapper(in: model, adapter: container)
        else { return false }
        let modules = Dictionary(model.namedModules(), uniquingKeysWith: { first, _ in first })
        var hasA: Set<String> = []
        var hasB: Set<String> = []
        for (key, _) in container.parameters.flattened() {
            guard key.hasSuffix(".lora_a") || key.hasSuffix(".lora_b") else { return false }
            let ownerPath = key.split(separator: ".").dropLast().joined(separator: ".")
            guard let target = modules[ownerPath],
                  MLXInferenceEngine.restorable(target),
                  (target as? QuantizedLinear)?.globalScale == nil
            else { return false }
            if key.hasSuffix(".lora_a") { hasA.insert(ownerPath) }
            else { hasB.insert(ownerPath) }
        }
        return !hasA.isEmpty && hasA == hasB
    }

    static func finalizeUniformServed(_ weights: LoRAContainer, on model: any LanguageModel) -> any ModelAdapter {
        weights.unload(from: model)
        MLXInferenceEngine.settle(model)
        if canWrap(weights, in: model) {
            return FastServedLoRAContainer(wrapping: weights)
        }
        return weights
    }

    private static func wrap(linear: Linear, loraA: MLXArray, loraB: MLXArray, scale: Float) -> Module {
        if let quantized = linear as? QuantizedLinear {
            return FastServedQuantizedLoRALinear(linear: quantized, loraA: loraA, loraB: loraB, scale: scale)
        }
        return FastServedLoRALinear(linear: linear, loraA: loraA, loraB: loraB, scale: scale)
    }

    public func load(into model: any LanguageModel) throws {
        guard let loraModel = model as? LoRAModel else {
            throw ModelAdapterError.incompatibleModelType
        }
        let layers = loraModel.loraLayers.suffix(configuration.numLayers)
        let keys = configuration.loraParameters.keys ?? loraModel.loraDefaultKeys
        let flat = Dictionary(uniqueKeysWithValues: base.parameters.flattened())
        let blockPaths = Dictionary(
            model.namedModules().map { (ObjectIdentifier($0.1), $0.0) },
            uniquingKeysWith: { first, _ in first }
        )
        let (staged, used) = try stageMatchingLayers(in: layers, keys: keys, blockPaths: blockPaths, flat: flat)
        let unused = flat.keys.filter { !used.contains($0) }.sorted()
        guard unused.isEmpty else {
            throw BasaltError.invalidRequestStructure(details: "adapter: unused parameter key(s) \(unused.joined(separator: ", "))")
        }
        guard !staged.isEmpty else { return }
        for (layer, updates) in staged {
            layer.update(modules: .unflattened(updates))
        }
        model.invalidateCompiledTraces()
    }

    private func stageMatchingLayers(
        in layers: ArraySlice<Module>,
        keys: [String],
        blockPaths: [ObjectIdentifier: String],
        flat: [String: MLXArray]
    ) throws -> ([(Module, [(String, Module)])], Set<String>) {
        var staged: [(Module, [(String, Module)])] = []
        var used: Set<String> = []
        let scale = configuration.loraParameters.scale
        for layer in layers {
            let prefix = blockPaths[ObjectIdentifier(layer)] ?? ""
            var updates: [(String, Module)] = []
            for (key, child) in layer.namedModules() where keys.contains(key) {
                let fullPath = prefix.isEmpty ? key : "\(prefix).\(key)"
                let aKey = "\(fullPath).lora_a"
                let bKey = "\(fullPath).lora_b"
                guard let loraA = flat[aKey], let loraB = flat[bKey] else { continue }
                guard !(child is LoRALayer) else {
                    throw BasaltError.invalidRequestStructure(details: "adapter: \(fullPath) already carries a LoRA layer")
                }
                guard let linear = child as? Linear,
                      (linear as? QuantizedLinear)?.globalScale == nil
                else { continue }
                updates.append((key, Self.wrap(linear: linear, loraA: loraA, loraB: loraB, scale: scale)))
                used.insert(aKey)
                used.insert(bKey)
            }
            if !updates.isEmpty {
                staged.append((layer, updates))
            }
        }
        return (staged, used)
    }

    public func fuse(with model: any LanguageModel) throws {
        guard let loraModel = model as? LoRAModel else {
            throw ModelAdapterError.incompatibleModelType
        }
        try load(into: model)
        let layers = loraModel.loraLayers.suffix(configuration.numLayers)
        let keys = configuration.loraParameters.keys ?? loraModel.loraDefaultKeys
        if Self.transformLayers(in: model, layers: layers, keys: keys, { (lora: LoRALayer) in lora.fused() }) {
            model.invalidateCompiledTraces()
        }
    }

    public func unload(from model: any LanguageModel) {
        guard let loraModel = model as? LoRAModel else { return }
        let layers = loraModel.loraLayers.suffix(configuration.numLayers)
        let keys = configuration.loraParameters.keys ?? loraModel.loraDefaultKeys
        if Self.transformLayers(in: model, layers: layers, keys: keys, { (lora: LoRALayer) in lora.reverted() }) {
            model.invalidateCompiledTraces()
        }
    }

    private static func transformLayers<T>(
        in model: Module,
        layers: ArraySlice<Module>,
        keys: [String],
        _ transform: (T) -> Module
    ) -> Bool {
        var replaced = false
        for layer in layers {
            var updates: [(String, Module)] = []
            for (key, child) in layer.namedModules() where keys.contains(key) {
                if let match = child as? T {
                    updates.append((key, transform(match)))
                }
            }
            if !updates.isEmpty {
                layer.update(modules: .unflattened(updates))
                replaced = true
            }
        }
        return replaced
    }
}

public final class FastServedQuantizedLoRALinear: QuantizedLinear, LoRALayer {
    public let scale: Float
    public let scaleBuffer: MLXArray
    public var loraEnabled: Bool = true
    @ParameterInfo(key: "lora_a") public var loraA: MLXArray
    @ParameterInfo(key: "lora_b") public var loraB: MLXArray

    public override func freeze(recursive: Bool = true, keys: [String]? = nil, strict: Bool = false) throws {
        let local = (keys ?? filterMap(filter: Self.filterLocalParameters).flattened().map(\.0))
            .filter { $0 != "lora_a" && $0 != "lora_b" }
        try super.freeze(recursive: recursive, keys: local, strict: strict)
    }

    public func fused() -> Module {
        let baseWeight = dequantized(
            weight,
            scales: scales,
            biases: biases,
            groupSize: groupSize,
            bits: bits,
            mode: mode,
            globalScale: globalScale
        )
        let dtype = baseWeight.dtype
        let scaledBT = (scale * loraB.T).asType(dtype)
        let aT = loraA.T.asType(dtype)
        return QuantizedLinear(
            weight: baseWeight + matmul(scaledBT, aT),
            bias: bias,
            groupSize: groupSize,
            bits: bits,
            mode: mode,
            globalScale: globalScale
        )
    }

    public override func callAsFunction(_ x: MLXArray) -> MLXArray {
        let baseInput = scales.dtype.isFloatingPoint && x.dtype != scales.dtype ? x.asType(scales.dtype) : x
        let y = super.callAsFunction(baseInput)
        guard loraEnabled else { return y }
        return FusedLoRADeltaKernel.apply(
            x: x, loraA: loraA, loraB: loraB, yBase: y, scaleBuffer: scaleBuffer
        )
    }

    public init(linear: QuantizedLinear, loraA: MLXArray, loraB: MLXArray, scale: Float) {
        self.scale = scale
        self.scaleBuffer = MLXArray([scale], [1])
        self._loraA.wrappedValue = loraA
        self._loraB.wrappedValue = loraB
        super.init(weight: linear.weight, bias: linear.bias, scales: linear.scales, biases: linear.biases, groupSize: linear.groupSize, bits: linear.bits, mode: linear.mode, globalScale: linear.globalScale)
        train(linear.training)
        freeze()
    }
}

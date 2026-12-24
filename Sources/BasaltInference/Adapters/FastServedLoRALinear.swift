import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

public struct ServedLoRATensorSnapshot: Sendable {
    public let data: Data
    public let shape: [Int]
    public let dtype: DType

    public init(_ array: MLXArray) {
        let copy = array.asData(access: .copy)
        self.data = copy.data
        self.shape = copy.shape
        self.dtype = copy.dType
    }

    public func makeArray() -> MLXArray {
        MLXArray(data, shape, dtype: dtype)
    }
}

public final class FastServedLoRALinear: Linear, LoRALayer {
    public let scale: Float
    public let loraBScaled: MLXArray
    public var loraEnabled: Bool = true
    @ParameterInfo(key: "lora_a") public var loraA: MLXArray
    @ParameterInfo(key: "lora_b") public var loraB: MLXArray

    public init(
        linear: Linear,
        loraA: MLXArray,
        loraB: MLXArray,
        loraBScaled: MLXArray,
        scale: Float
    ) {
        self.scale = scale
        self.loraBScaled = loraBScaled
        self._loraA.wrappedValue = loraA
        self._loraB.wrappedValue = loraB
        super.init(weight: linear.weight, bias: linear.bias)
        train(linear.training)
        freeze()
    }

    public convenience init(linear: Linear, loraA: MLXArray, loraB: MLXArray, scale: Float) {
        let outDType = FastServedLoRAContainer.outputDType(of: linear)
        let scaled = FastServedLoRAContainer.preScaleB(loraB, scale: scale, outputDType: outDType)
        self.init(linear: linear, loraA: loraA, loraB: loraB, loraBScaled: scaled, scale: scale)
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
        return FusedLoRADeltaKernel.apply(x: x, loraA: loraA, loraBScaled: loraBScaled, yBase: y)
    }
}

public final class FastServedQuantizedLoRALinear: QuantizedLinear, LoRALayer {
    public let scale: Float
    public let loraBScaled: MLXArray
    public var loraEnabled: Bool = true
    @ParameterInfo(key: "lora_a") public var loraA: MLXArray
    @ParameterInfo(key: "lora_b") public var loraB: MLXArray

    public init(
        linear: QuantizedLinear,
        loraA: MLXArray,
        loraB: MLXArray,
        loraBScaled: MLXArray,
        scale: Float
    ) {
        self.scale = scale
        self.loraBScaled = loraBScaled
        self._loraA.wrappedValue = loraA
        self._loraB.wrappedValue = loraB
        precondition(linear.globalScale == nil, "FastServedQuantizedLoRALinear requires globalScale == nil")
        super.init(weight: linear.weight, scales: linear.scales, biases: linear.biases,
                   groupSize: linear.groupSize, bits: linear.bits, mode: linear.mode)
        self.bias = linear.bias
        train(linear.training)
        freeze()
    }

    public convenience init(linear: QuantizedLinear, loraA: MLXArray, loraB: MLXArray, scale: Float) {
        let outDType = FastServedLoRAContainer.outputDType(of: linear)
        let scaled = FastServedLoRAContainer.preScaleB(loraB, scale: scale, outputDType: outDType)
        self.init(linear: linear, loraA: loraA, loraB: loraB, loraBScaled: scaled, scale: scale)
    }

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
        return FusedLoRADeltaKernel.apply(x: x, loraA: loraA, loraBScaled: loraBScaled, yBase: y)
    }
}

public struct FastServedLoRAContainer: ModelAdapter, Sendable {
    public let base: LoRAContainer
    public let scaledB: [String: ServedLoRATensorSnapshot]

    public var configuration: LoRAConfiguration { base.configuration }

    public init(wrapping base: LoRAContainer, model: Module) {
        let modules = Dictionary(model.namedModules(), uniquingKeysWith: { first, _ in first })
        let scale = base.configuration.loraParameters.scale
        var pending: [(String, MLXArray)] = []
        for (key, value) in base.parameters.flattened() where key.hasSuffix(".lora_b") {
            let ownerPath = key.split(separator: ".").dropLast().joined(separator: ".")
            let outDType = modules[ownerPath].map(Self.outputDType(of:)) ?? .float32
            pending.append((ownerPath, (scale * value.asType(.float32)).asType(outDType)))
        }
        if !pending.isEmpty {
            eval(pending.map(\.1))
        }
        var snapshots: [String: ServedLoRATensorSnapshot] = [:]
        snapshots.reserveCapacity(pending.count)
        for (ownerPath, array) in pending {
            snapshots[ownerPath] = ServedLoRATensorSnapshot(array)
        }
        self.base = base
        self.scaledB = snapshots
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
            guard let target = modules[ownerPath], MLXInferenceEngine.restorable(target) else { return false }
            if key.hasSuffix(".lora_a") { hasA.insert(ownerPath) }
            else { hasB.insert(ownerPath) }
        }
        return !hasA.isEmpty && hasA == hasB
    }

    static func finalizeUniformServed(_ weights: LoRAContainer, on model: any LanguageModel) -> any ModelAdapter {
        weights.unload(from: model)
        if canWrap(weights, in: model) {
            let fast = FastServedLoRAContainer(wrapping: weights, model: model)
            MLXInferenceEngine.settle(model)
            return fast
        }
        MLXInferenceEngine.settle(model)
        return weights
    }

    static func outputDType(of module: Module) -> DType {
        if let quantized = module as? QuantizedLinear {
            return quantized.scales.dtype.isFloatingPoint ? quantized.scales.dtype : .float32
        }
        if let linear = module as? Linear {
            return linear.weight.dtype.isFloatingPoint ? linear.weight.dtype : .float32
        }
        return .float32
    }

    static func preScaleB(_ loraB: MLXArray, scale: Float, outputDType: DType) -> MLXArray {
        let scaled = (scale * loraB.asType(.float32)).asType(outputDType)
        eval(scaled)
        return scaled
    }

    private static func wrap(
        linear: Linear,
        loraA: MLXArray,
        loraB: MLXArray,
        loraBScaled: MLXArray,
        scale: Float
    ) -> Module {
        if let quantized = linear as? QuantizedLinear {
            return FastServedQuantizedLoRALinear(
                linear: quantized, loraA: loraA, loraB: loraB, loraBScaled: loraBScaled, scale: scale
            )
        }
        return FastServedLoRALinear(
            linear: linear, loraA: loraA, loraB: loraB, loraBScaled: loraBScaled, scale: scale
        )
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
        let used = replaceMatchingLayers(in: layers, keys: keys, blockPaths: blockPaths, flat: flat)
        if !used.isEmpty {
            model.invalidateCompiledTraces()
        }
        let unused = flat.keys.filter { !used.contains($0) }.sorted()
        guard unused.isEmpty else {
            if !used.isEmpty { unload(from: model) }
            throw BasaltError.invalidRequestStructure(details: "adapter: unused parameter key(s) \(unused.joined(separator: ", "))")
        }
    }

    private func replaceMatchingLayers(
        in layers: ArraySlice<Module>,
        keys: [String],
        blockPaths: [ObjectIdentifier: String],
        flat: [String: MLXArray]
    ) -> Set<String> {
        var used: Set<String> = []
        let scale = configuration.loraParameters.scale
        for layer in layers {
            let prefix = blockPaths[ObjectIdentifier(layer)] ?? ""
            var updates: [(String, Module)] = []
            for (key, child) in layer.namedModules() where keys.contains(key) {
                let fullPath = prefix.isEmpty ? key : "\(prefix).\(key)"
                let aKey = "\(fullPath).lora_a"
                let bKey = "\(fullPath).lora_b"
                guard let linear = child as? Linear,
                      let loraA = flat[aKey],
                      let loraB = flat[bKey],
                      let bSnap = scaledB[fullPath] else { continue }
                let expectedDType = Self.outputDType(of: linear)
                let rawScaled = bSnap.makeArray()
                let bScaled = rawScaled.dtype == expectedDType ? rawScaled : rawScaled.asType(expectedDType)
                updates.append((key, Self.wrap(linear: linear, loraA: loraA, loraB: loraB, loraBScaled: bScaled, scale: scale)))
                used.insert(aKey)
                used.insert(bKey)
            }
            if !updates.isEmpty {
                layer.update(modules: .unflattened(updates))
            }
        }
        return used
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

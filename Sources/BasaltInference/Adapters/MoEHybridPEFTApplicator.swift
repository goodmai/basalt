import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

public enum MoEHybridPEFTKind: String, Sendable, Equatable, CaseIterable {
    case qaLoRA
    case qpissa
    case qdora
    case rsLoRA
}

public struct MoEHybridPEFTOptions: Sendable, Equatable {
    public var useRSLoRA: Bool
    public var loraAlpha: Float?
    public var niterSVD: Int
    public var loraPlusRatio: Float
    public var layers: [Int]?
    public var targetSuffixes: [String]?
    public var seed: UInt64

    public init(_ configure: (inout Self) -> Void = { _ in }) {
        self.useRSLoRA = false
        self.loraAlpha = nil
        self.niterSVD = 4
        self.loraPlusRatio = LoRAPlusMath.defaultRatio
        self.layers = nil
        self.targetSuffixes = nil
        self.seed = 42
        configure(&self)
    }
}

public struct MoEHybridPEFTConfig: Sendable, Equatable {
    public var kind: MoEHybridPEFTKind
    public var rank: Int
    public var groupSize: Int?
    public var scale: Float
    public var options: MoEHybridPEFTOptions

    public init(
        kind: MoEHybridPEFTKind,
        rank: Int = 16,
        groupSize: Int? = nil,
        scale: Float = 10.0,
        options: MoEHybridPEFTOptions = MoEHybridPEFTOptions()
    ) {
        self.kind = kind
        self.rank = rank
        self.groupSize = groupSize
        self.scale = scale
        self.options = options
    }

    public var effectiveUseRSLoRA: Bool { kind == .rsLoRA || options.useRSLoRA }
    public var effectiveQAGroupSize: Int? { kind == .qaLoRA ? (groupSize ?? 64) : (kind == .rsLoRA ? groupSize : nil) }

    public func resolvedScale(prefix: String = "moe_hybrid_peft") throws(BasaltError) -> Float {
        try AdapterScalePolicy.resolveScale(
            rank: rank, loraAlpha: options.loraAlpha, useRSLoRA: effectiveUseRSLoRA, defaultScale: scale, prefix: prefix
        )
    }

    public func validate(prefix: String = "moe_hybrid_peft") throws(BasaltError) -> Float {
        let resolved = try resolvedScale(prefix: prefix)
        guard AdapterMethod.allowedRanks.contains(rank) else {
            throw .invalidRequestStructure(details: "\(prefix): rank must lie in \(AdapterMethod.allowedRanks)")
        }
        guard LoftQConfig.allowedPowerIterations.contains(options.niterSVD) else {
            throw .invalidRequestStructure(details: "\(prefix): niterSVD must lie in \(LoftQConfig.allowedPowerIterations)")
        }
        try LoRAPlusMath.validate(ratio: options.loraPlusRatio, prefix: prefix)
        if let qaGroup = effectiveQAGroupSize {
            try QALoRAConfig(rank: rank, groupSize: qaGroup, scale: resolved).validate(prefix: prefix)
        }
        if let layers = options.layers, layers.isEmpty || layers.contains(where: { $0 < 0 }) {
            throw .invalidRequestStructure(details: "\(prefix): layers must be non-empty non-negative indices")
        }
        if let suffixes = options.targetSuffixes, suffixes.isEmpty || suffixes.contains(where: \.isEmpty) {
            throw .invalidRequestStructure(details: "\(prefix): targetSuffixes must contain non-empty strings")
        }
        return resolved
    }
}

public struct ZeroDequantMergeReport: Sendable, Equatable {
    public let path: String
    public let weightBitIdentical: Bool
    public let scalesBitIdentical: Bool
    public let maxBiasDelta: Float
}

public struct LoRAPlusParameterGroups: Sendable, Equatable {
    public let slowKeys: [String]
    public let fastKeys: [String]
    public let slowLR: Float
    public let fastLR: Float
    public let ratio: Float
}

struct DoRASwitchContext {
    let baseWeight: MLXArray
    let indices: MLXArray
    let a: MLXArray
    let b: MLXArray
    let scale: Float
    let magnitude: MLXArray
    let bias: MLXArray?
}

struct PackedTensorTriple {
    let w: MLXArray
    let s: MLXArray
    let b: MLXArray?
}

struct SwitchSpectralFactors {
    let a: MLXArray
    let b: MLXArray
    let residualWeight: MLXArray
    let residualScales: MLXArray?
    let residualBiases: MLXArray?
    let residualGlobalScale: MLXArray?
    let magnitude: MLXArray?
    let scale: Float
    let isDoRA: Bool
}

enum SwitchSpectralMath: Sendable {
    static let trainableKeys: Set<String> = ["lora_a", "lora_b"]
    static let doraTrainableKeys: Set<String> = ["lora_a", "lora_b", "m"]

    static func factorProduct(a: MLXArray, b: MLXArray, scale: Float) -> MLXArray {
        MLXArray(scale) * matmul(a.asType(.float32), b.asType(.float32)).swappedAxes(-1, -2)
    }

    static func applyDoRAScale(out: MLXArray, context ctx: DoRASwitchContext) -> MLXArray {
        let adapted = ctx.baseWeight.asType(.float32) + factorProduct(a: ctx.a, b: ctx.b, scale: ctx.scale)
        let denom = stopGradient(MLX.maximum(MLXLinalg.norm(adapted, axis: -1), MLXArray(Float(1e-8))))
        let gathered = MLX.expandedDimensions((ctx.magnitude.asType(.float32) / denom).asType(out.dtype)[ctx.indices], axis: -2)
        guard let bias = ctx.bias else { return out * gathered }
        let biasExp = MLX.expandedDimensions(bias[ctx.indices], axis: -2).asType(out.dtype)
        return (out - biasExp) * gathered + biasExp
    }

    static func fusedWeight(
        baseWeight: MLXArray, a: MLXArray, b: MLXArray, scale: Float, magnitude: MLXArray?
    ) -> MLXArray {
        let adapted = baseWeight.asType(.float32) + factorProduct(a: a, b: b, scale: scale)
        guard let magnitude else { return adapted }
        let denom = MLX.maximum(MLXLinalg.norm(adapted, axis: -1), MLXArray(Float(1e-8)))
        return adapted * (magnitude.asType(.float32) / denom).expandedDimensions(axis: -1)
    }

    static func prepareFactors(
        layer: SwitchLinear, shape: SwitchLinearShape, config: MoEHybridPEFTConfig, scale: Float
    ) throws(BasaltError) -> SwitchSpectralFactors {
        let snap = try QALoRASwitchMath.snapshot(of: layer, shape: shape)
        let dtype = QALoRASwitchMath.computeType(of: layer)
        if config.kind == .rsLoRA {
            let bound = Float(1.0) / Float(max(1, shape.inputDims)).squareRoot()
            let a = MLXRandom.uniform(low: -bound, high: bound, [shape.numExperts, shape.inputDims, config.rank], dtype: .float32).asType(dtype)
            let b = MLXArray.zeros([shape.numExperts, config.rank, shape.outputDims], dtype: dtype)
            eval(a, b)
            return SwitchSpectralFactors(
                a: a, b: b, residualWeight: snap.weight, residualScales: snap.scales,
                residualBiases: snap.biases, residualGlobalScale: snap.globalScale, magnitude: nil, scale: scale, isDoRA: false
            )
        }
        let dense = (layer as? QuantizedSwitchLinear).map { QALoRASwitchMath.dequantizeSwitch($0, snapshot: snap) } ?? snap.weight.asType(.float32)
        let format = try (layer as? QuantizedSwitchLinear).map { try QALoRASwitchMath.targetFormat(of: $0) }
        return try decomposeExperts(dense: dense, format: format, dtype: dtype, config: config, scale: scale)
    }

    private static func decomposeExperts(
        dense: MLXArray, format: QuantAlignedTargetFormat?, dtype: DType, config: MoEHybridPEFTConfig, scale: Float
    ) throws(BasaltError) -> SwitchSpectralFactors {
        let isDoRA = config.kind == .qdora
        var (aList, bList, wList, sList, biList, gsList, magList) = ([MLXArray](), [MLXArray](), [MLXArray](), [MLXArray](), [MLXArray](), [MLXArray](), [MLXArray]())
        for idx in 0 ..< dense.dim(0) {
            let (w, expertSeed) = (dense[idx], config.options.seed &+ UInt64(idx))
            if isDoRA { magList.append(MLX.maximum(MLXLinalg.norm(w, axis: 1), MLXArray(Float(1e-8))).asType(dtype)) }
            if let format {
                let opts = QuantAlignedDecomposeOptions(rank: config.rank, scale: scale, niterSVD: config.options.niterSVD, seed: expertSeed, dtype: dtype)
                let res = try QPiSSAInitializer.decompose(weight: w, format: format, options: opts)
                aList.append(res.a.asType(dtype)); bList.append(res.b.asType(dtype))
                wList.append(res.packed.wq); sList.append(res.packed.scales)
                if let bi = res.packed.biases { biList.append(bi) }
                if let gs = res.packed.globalScale { gsList.append(gs) }
            } else {
                let (a, b) = try QuantAlignedQuantizer.svdFactors(w, rank: config.rank, scale: scale, niterSVD: config.options.niterSVD, seed: expertSeed)
                aList.append(a.asType(dtype)); bList.append(b.asType(dtype))
                wList.append((w - SpectralLoRAMath.factorProduct(a: a, b: b, scale: scale)).asType(dtype))
            }
        }
        let stacked = (MLX.stacked(aList, axis: 0), MLX.stacked(bList, axis: 0), MLX.stacked(wList, axis: 0))
        let stackedS = sList.isEmpty ? nil : MLX.stacked(sList, axis: 0)
        let stackedBi = biList.isEmpty ? nil : MLX.stacked(biList, axis: 0)
        let stackedGS = gsList.isEmpty ? nil : MLX.stacked(gsList, axis: 0)
        let stackedMag = magList.isEmpty ? nil : MLX.stacked(magList, axis: 0)
        eval(stacked.0, stacked.1, stacked.2)
        if let stackedS { eval(stackedS) }; if let stackedBi { eval(stackedBi) }
        if let stackedGS { eval(stackedGS) }; if let stackedMag { eval(stackedMag) }
        return SwitchSpectralFactors(
            a: stacked.0, b: stacked.1, residualWeight: stacked.2, residualScales: stackedS,
            residualBiases: stackedBi, residualGlobalScale: stackedGS, magnitude: stackedMag, scale: scale, isDoRA: isDoRA
        )
    }
}

public final class SwitchSpectralLoRALinear: SwitchLinear, ParameterEfficientLayer {
    public let switchShape: SwitchLinearShape
    public let scale: Float
    public let isDoRA: Bool
    private let scaleScalar: MLXArray
    private let snapshot: SwitchParameterSnapshot
    @ParameterInfo(key: "lora_a") public var loraA: MLXArray
    @ParameterInfo(key: "lora_b") public var loraB: MLXArray
    @ParameterInfo(key: "m") public var magnitude: MLXArray?
    public var adapterScale: Float { scale }
    public var loraEnabled: Bool = true

    public override func freeze(recursive: Bool = true, keys: [String]? = nil, strict: Bool = false) throws {
        let trainable = isDoRA ? SwitchSpectralMath.doraTrainableKeys : SwitchSpectralMath.trainableKeys
        let local = keys ?? filterMap(filter: Self.filterLocalParameters).flattened().map(\.0)
        try super.freeze(recursive: recursive, keys: keys == nil ? local.filter { !trainable.contains($0) } : local, strict: strict)
    }

    public func materializeDeltaWeight() -> MLXArray {
        let base = QALoRASwitchMath.parameters(of: self)["weight"] ?? snapshot.weight
        return SwitchSpectralMath.fusedWeight(baseWeight: base, a: loraA, b: loraB, scale: scale, magnitude: magnitude)
            - snapshot.weight.asType(.float32)
    }

    public func fused() -> Module {
        let base = QALoRASwitchMath.parameters(of: self)["weight"] ?? snapshot.weight
        let merged = SwitchSpectralMath.fusedWeight(baseWeight: base, a: loraA, b: loraB, scale: scale, magnitude: magnitude)
            .asType(snapshot.weight.dtype)
        eval(merged)
        return QALoRASwitchMath.buildDenseSwitch(snapshot, weight: merged)
    }

    public func reverted() -> Module { QALoRASwitchMath.buildDenseSwitch(snapshot) }

    public override func callAsFunction(_ x: MLXArray, _ indices: MLXArray, sortedIndices: Bool = false) -> MLXArray {
        let baseWeight = QALoRASwitchMath.parameters(of: self)["weight"] ?? snapshot.weight
        let baseInput = BasisLayerSupport.castIfNeeded(x, to: baseWeight.dtype)
        let baseOut = super.callAsFunction(baseInput, indices, sortedIndices: sortedIndices)
        guard loraEnabled else { return baseOut }
        let delta = QALoRASwitchMath.forwardDelta(SwitchForwardInputs(
            x: baseInput, indices: indices, sortedIndices: sortedIndices,
            loraA: loraA, loraB: loraB, groupSize: 1, scale: scale, scaleScalar: scaleScalar
        ))
        let out = baseOut + BasisLayerSupport.castIfNeeded(delta, to: baseOut.dtype)
        guard let magnitude else { return out }
        return SwitchSpectralMath.applyDoRAScale(
            out: out, context: DoRASwitchContext(baseWeight: baseWeight, indices: indices, a: loraA, b: loraB, scale: scale, magnitude: magnitude, bias: snapshot.bias)
        )
    }

    public init(switchLinear: SwitchLinear, config: MoEHybridPEFTConfig) throws(BasaltError) {
        let shape = try QALoRASwitchMath.shape(of: switchLinear)
        let resolvedScale = try config.validate(prefix: "moe_hybrid_peft")
        let snap = try QALoRASwitchMath.snapshot(of: switchLinear, shape: shape)
        let factors = try SwitchSpectralMath.prepareFactors(layer: switchLinear, shape: shape, config: config, scale: resolvedScale)
        self.switchShape = shape; self.scale = resolvedScale; self.isDoRA = factors.isDoRA
        self.scaleScalar = BasisLayerSupport.makeScaleScalar(resolvedScale, dtype: factors.a.dtype)
        self.snapshot = snap; self._loraA.wrappedValue = factors.a; self._loraB.wrappedValue = factors.b
        self._magnitude.wrappedValue = factors.magnitude
        super.init(inputDims: shape.inputDims, outputDims: shape.outputDims, numExperts: shape.numExperts, weight: factors.residualWeight, bias: snap.bias)
        train(switchLinear.training); freeze()
    }
}

public enum MoEHybridPEFTApplicator {
    public static let defaultTargetSuffixes: [String] = [
        "in_proj", "in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b",
        "out_proj", "o_proj", "q_proj", "k_proj", "v_proj",
        "a_proj", "b_proj", "w_proj", "g_proj",
        "gate_proj", "up_proj", "down_proj", "gate_up_proj",
    ]

    private struct ResolvedTarget { let fullPath: String; let module: Module }

    @discardableResult
    public static func apply(to model: Module, config: MoEHybridPEFTConfig) throws(BasaltError) -> [String] {
        let resolvedScale = try config.validate(prefix: "moe_hybrid_peft")
        guard !model.namedModules().contains(where: { $0.1 is LoRALayer || $0.1 is any WSCResidualLayer }) else {
            throw .invalidRequestStructure(details: "moe_hybrid_peft: an adapter is already applied; revert it before applying another")
        }
        let targets = try resolveTargets(in: model, config: config)
        try validateTargets(targets, config: config, scale: resolvedScale)
        var replacements: [(String, Module)] = []
        for target in targets {
            replacements.append((target.fullPath, try wrapModule(target.module, config: config, scale: resolvedScale)))
        }
        model.freeze()
        PHMAdapterApplicator.updateLeafModules(in: model, updates: replacements)
        MLXInferenceEngine.settle(model)
        return replacements.map(\.0)
    }

    @discardableResult
    public static func revert(in model: Module) -> [String] { PHMAdapterApplicator.revert(in: model) }

    @discardableResult
    public static func fuse(in model: Module) -> [String] { PHMAdapterApplicator.fuse(in: model) }

    @discardableResult
    public static func fuseZeroDequant(in model: Module) throws(BasaltError) -> [ZeroDequantMergeReport] {
        var (updates, reports) = ([(String, Module)](), [ZeroDequantMergeReport]())
        for (path, module) in model.namedModules().sorted(by: { $0.0 < $1.0 }) where !path.isEmpty && module is LoRALayer {
            let entry = try buildZeroDequantEntry(path: path, module: module)
            updates.append((path, entry.fused)); reports.append(entry.report)
        }
        guard !updates.isEmpty else {
            throw .invalidRequestStructure(details: "moe_hybrid_peft: no QA-LoRA adapters found for zero-dequant merge")
        }
        PHMAdapterApplicator.updateLeafModules(in: model, updates: updates)
        MLXInferenceEngine.settle(model)
        return reports
    }

    public static func parameterGroups(
        in model: Module, baseLR: Float, loraPlusRatio: Float
    ) throws(BasaltError) -> LoRAPlusParameterGroups {
        guard baseLR.isFinite, baseLR > 0 else {
            throw .invalidRequestStructure(details: "moe_hybrid_peft: baseLR must be finite and positive")
        }
        try LoRAPlusMath.validate(ratio: loraPlusRatio, prefix: "moe_hybrid_peft")
        var (slowKeys, fastKeys) = ([String](), [String]())
        for (key, _) in model.trainableParameters().flattened().sorted(by: { $0.0 < $1.0 }) {
            if LoRAPlusMath.isFastGroupParameter(key: key) { fastKeys.append(key) } else { slowKeys.append(key) }
        }
        return LoRAPlusParameterGroups(
            slowKeys: slowKeys, fastKeys: fastKeys, slowLR: baseLR,
            fastLR: LoRAPlusMath.fastLearningRate(baseLR: baseLR, ratio: loraPlusRatio), ratio: loraPlusRatio
        )
    }

    public static func makeOptimizer(
        baseLR: Float, loraPlusRatio: Float, weightDecay: Float = TrainingOptimizerFactory.defaultWeightDecay
    ) throws(BasaltError) -> sending TrainingOptimizer {
        guard baseLR.isFinite, baseLR > 0 else {
            throw .invalidRequestStructure(details: "moe_hybrid_peft: baseLR must be finite and positive")
        }
        try LoRAPlusMath.validate(ratio: loraPlusRatio, prefix: "moe_hybrid_peft")
        var options = TrainingOptimizerOptions(kind: .adamw, weightDecay: weightDecay)
        options.loraPlusRatio = loraPlusRatio
        return TrainingOptimizerFactory.make(options: options, learningRate: baseLR)
    }
}

extension MoEHybridPEFTApplicator {
    public static func canonicalSuffix(_ raw: String) -> String {
        var result = ""
        let chars = Array(raw)
        for (index, ch) in chars.enumerated() {
            if ch.isUppercase {
                let prevLower = index > 0 && (chars[index - 1].isLowercase || chars[index - 1].isNumber)
                let nextLower = index + 1 < chars.count && chars[index + 1].isLowercase
                if index > 0 && (prevLower || nextLower) && chars[index - 1] != "_" && chars[index - 1] != "." {
                    result.append("_")
                }
                result.append(ch.lowercased())
            } else {
                result.append(ch)
            }
        }
        return result
    }

    private static func matchesSuffix(_ key: String, suffixes: [String]) -> Bool {
        for raw in suffixes {
            let suffix = canonicalSuffix(raw)
            if suffix.contains(".") {
                if key == suffix { return true }
            } else if key == suffix || key.hasSuffix(".\(suffix)") {
                return true
            } else if suffix == "in_proj", let last = key.split(separator: ".").last, last.hasPrefix("in_proj_") {
                return true
            }
        }
        return false
    }

    private static func isEligible(_ module: Module) -> Bool {
        let kind = ObjectIdentifier(type(of: module))
        return MLXInferenceEngine.restorableForLoRA(module)
            || kind == ObjectIdentifier(SwitchLinear.self)
            || kind == ObjectIdentifier(QuantizedSwitchLinear.self)
    }

    private static func resolveTargets(in model: Module, config: MoEHybridPEFTConfig) throws(BasaltError) -> [ResolvedTarget] {
        let blocks = LeJEPABackbone.layers(of: model)
        let suffixes = (config.options.targetSuffixes ?? defaultTargetSuffixes).sorted()
        var targets: [ResolvedTarget] = []
        if blocks.isEmpty {
            if let layers = config.options.layers, layers != [0] {
                throw .invalidRequestStructure(details: "moe_hybrid_peft: model has no layer array for layers \(layers)")
            }
            for (path, module) in model.namedModules().sorted(by: { $0.0 < $1.0 })
            where !path.isEmpty && matchesSuffix(path, suffixes: suffixes) && isEligible(module) {
                targets.append(ResolvedTarget(fullPath: path, module: module))
            }
        } else {
            let chosen = Array(Set(config.options.layers ?? Array(blocks.indices))).sorted()
            guard !chosen.isEmpty, chosen.allSatisfy(blocks.indices.contains) else {
                throw .invalidRequestStructure(details: "moe_hybrid_peft: layers must be a non-empty subset of 0..<\(blocks.count)")
            }
            let blockPaths = Dictionary(model.namedModules().map { (ObjectIdentifier($0.1), $0.0) }, uniquingKeysWith: { first, _ in first })
            for index in chosen {
                let prefix = blockPaths[ObjectIdentifier(blocks[index])] ?? ""
                for (key, child) in blocks[index].namedModules().sorted(by: { $0.0 < $1.0 })
                where !key.isEmpty && matchesSuffix(key, suffixes: suffixes) && isEligible(child) {
                    targets.append(ResolvedTarget(fullPath: prefix.isEmpty ? key : "\(prefix).\(key)", module: child))
                }
            }
        }
        guard !targets.isEmpty else {
            throw .invalidRequestStructure(details: "moe_hybrid_peft: no MoE SwitchLinear or GatedDeltaNet Linear layer matched target suffixes")
        }
        return targets
    }

    private static func validateTargets(_ targets: [ResolvedTarget], config: MoEHybridPEFTConfig, scale: Float) throws(BasaltError) {
        for target in targets {
            if let sw = target.module as? SwitchLinear {
                let shape = try QALoRASwitchMath.shape(of: sw)
                if let qaGroup = config.effectiveQAGroupSize {
                    let qaCfg = QALoRASwitchConfig(rank: config.rank, groupSize: qaGroup, scale: scale, useRSLoRA: config.effectiveUseRSLoRA, loraAlpha: config.options.loraAlpha)
                    _ = try qaCfg.validate(shape: shape, prefix: "moe_hybrid_peft (\(target.fullPath))")
                }
                if let qsw = sw as? QuantizedSwitchLinear, config.kind == .qpissa || config.kind == .qdora {
                    _ = try QALoRASwitchMath.targetFormat(of: qsw)
                }
            } else if let linear = target.module as? Linear, let qaGroup = config.effectiveQAGroupSize {
                let (outDims, inDims) = linear.shape
                try QALoRAConfig(rank: config.rank, groupSize: qaGroup, scale: scale)
                    .validate(inputDim: inDims, outputDim: outDims, prefix: "moe_hybrid_peft (\(target.fullPath))")
            }
        }
    }

    private static func wrapModule(_ module: Module, config: MoEHybridPEFTConfig, scale: Float) throws(BasaltError) -> Module {
        if let sw = module as? SwitchLinear {
            if let qaGroup = config.effectiveQAGroupSize {
                let qaCfg = QALoRASwitchConfig(rank: config.rank, groupSize: qaGroup, scale: scale, useRSLoRA: config.effectiveUseRSLoRA, loraAlpha: config.options.loraAlpha)
                return try QALoRASwitchLinear.from(switchLinear: sw, config: qaCfg)
            }
            if let qsw = sw as? QuantizedSwitchLinear {
                return try QuantizedSwitchSpectralLoRALinear(switchLinear: qsw, config: config)
            }
            return try SwitchSpectralLoRALinear(switchLinear: sw, config: config)
        }
        guard let linear = module as? Linear else {
            throw .invalidRequestStructure(details: "moe_hybrid_peft: unsupported module type \(type(of: module))")
        }
        if let qaGroup = config.effectiveQAGroupSize {
            return try QALoRALinear.from(linear: linear, rank: config.rank, groupSize: qaGroup, scale: scale)
        }
        return switch config.kind {
        case .rsLoRA: try SpectralLoRALinear.from(linear: linear, rank: config.rank, scale: scale, initMethod: .standard)
        case .qpissa: try SpectralLoRALinear.from(linear: linear, rank: config.rank, scale: scale, initMethod: .qpissa)
        case .qdora: try wrapDoRALinear(linear, config: config, scale: scale)
        case .qaLoRA: throw .invalidRequestStructure(details: "moe_hybrid_peft: qaLoRA requires a valid groupSize")
        }
    }

    private static func wrapDoRALinear(_ linear: Linear, config: MoEHybridPEFTConfig, scale: Float) throws(BasaltError) -> Module {
        let (dtype, dense) = (PEFTLoRAReader.computeType(of: linear), SpectralLoRAMath.baseDenseWeight(of: linear))
        let mag = MLX.maximum(MLXLinalg.norm(dense, axis: 1), MLXArray(Float(1e-8))).asType(dtype)
        eval(mag)
        if let meta = QuantAlignedTargetFormat.from(linear: linear) {
            let opts = QuantAlignedDecomposeOptions(rank: config.rank, scale: scale, niterSVD: config.options.niterSVD, seed: config.options.seed, dtype: dtype, directGlobalScale: meta.directGlobalScale)
            let res = try QPiSSAInitializer.decompose(weight: dense, format: meta.format, options: opts)
            let factors = SpectralPreparedFactors(a: res.a, b: res.b, preparedResidual: .custom(res.packed), magnitude: mag)
            if SpectralLoRALinear.usesCustomBaseWrapper(linear) {
                return try SpectralDoRALinear(linear: linear, scale: scale, initMethod: .qpissa, factors: factors)
            }
            return try SpectralDoRALinear.wrappedPrepared(linear: linear, scale: scale, initMethod: .qpissa, factors: factors)
        }
        let (a, b) = try QuantAlignedQuantizer.svdFactors(dense, rank: config.rank, scale: scale, niterSVD: config.options.niterSVD, seed: config.options.seed)
        let factors = SpectralPreparedFactors(a: a, b: b, residual: dense - SpectralLoRAMath.factorProduct(a: a, b: b, scale: scale), magnitude: mag)
        return try SpectralDoRALinear(linear: linear, scale: scale, initMethod: .qpissa, factors: factors)
    }
}

extension MoEHybridPEFTApplicator {
    private static func buildZeroDequantEntry(path: String, module: Module) throws(BasaltError) -> (fused: Module, report: ZeroDequantMergeReport) {
        if let qa = module as? QuantizedQALoRALinear {
            let orig = PackedTensorTriple(w: qa.weight, s: qa.scales, b: qa.biases)
            let fused = try qa.fusedZeroDequant()
            return (fused, verifyBitIdentity(path: path, orig: orig, fused: PackedTensorTriple(w: fused.weight, s: fused.scales, b: fused.biases)))
        }
        if let qaSw = module as? QuantizedQALoRASwitchLinear {
            let op = QALoRASwitchMath.parameters(of: qaSw)
            guard let ow = op["weight"], let os = op["scales"] else {
                throw .invalidRequestStructure(details: "moe_hybrid_peft: \(path) missing packed weight or scales")
            }
            let fused = try qaSw.fusedZeroDequant()
            let fp = QALoRASwitchMath.parameters(of: fused)
            guard let fw = fp["weight"], let fs = fp["scales"] else {
                throw .invalidRequestStructure(details: "moe_hybrid_peft: \(path) fused module missing packed weight or scales")
            }
            return (fused, verifyBitIdentity(path: path, orig: PackedTensorTriple(w: ow, s: os, b: op["biases"]), fused: PackedTensorTriple(w: fw, s: fs, b: fp["biases"])))
        }
        throw .invalidRequestStructure(details: "moe_hybrid_peft: layer \(path) (\(type(of: module))) does not support zero-dequant merge")
    }

    private static func verifyBitIdentity(path: String, orig: PackedTensorTriple, fused: PackedTensorTriple) -> ZeroDequantMergeReport {
        let maxBiasDelta: Float = switch (orig.b, fused.b) {
        case (let ob?, let fb?): abs(fb.asType(.float32) - ob.asType(.float32)).max().item(Float.self)
        default: 0
        }
        return ZeroDequantMergeReport(
            path: path, weightBitIdentical: (fused.w .== orig.w).all().item(Bool.self),
            scalesBitIdentical: (fused.s .== orig.s).all().item(Bool.self), maxBiasDelta: maxBiasDelta
        )
    }
}

public final class QuantizedSwitchSpectralLoRALinear: QuantizedSwitchLinear, ParameterEfficientLayer {
    public let switchShape: SwitchLinearShape
    public let scale: Float
    public let isDoRA: Bool
    private let scaleScalar: MLXArray
    private let snapshot: SwitchParameterSnapshot
    @ParameterInfo(key: "lora_a") public var loraA: MLXArray
    @ParameterInfo(key: "lora_b") public var loraB: MLXArray
    @ParameterInfo(key: "m") public var magnitude: MLXArray?
    public var adapterScale: Float { scale }
    public var loraEnabled: Bool = true

    public override func freeze(recursive: Bool = true, keys: [String]? = nil, strict: Bool = false) throws {
        let trainable = isDoRA ? SwitchSpectralMath.doraTrainableKeys : SwitchSpectralMath.trainableKeys
        let local = keys ?? filterMap(filter: Self.filterLocalParameters).flattened().map(\.0)
        try super.freeze(recursive: recursive, keys: keys == nil ? local.filter { !trainable.contains($0) } : local, strict: strict)
    }

    public func materializeDeltaWeight() -> MLXArray {
        SwitchSpectralMath.fusedWeight(baseWeight: currentResidualDense(), a: loraA, b: loraB, scale: scale, magnitude: magnitude)
            - QALoRASwitchMath.dequantizeSwitch(self, snapshot: snapshot)
    }

    public func fused() -> Module {
        let merged = SwitchSpectralMath.fusedWeight(baseWeight: currentResidualDense(), a: loraA, b: loraB, scale: scale, magnitude: magnitude)
            .asType(QALoRASwitchMath.computeType(of: self))
        return QuantizedSwitchLinear(QALoRASwitchMath.buildDenseSwitch(snapshot, weight: merged), groupSize: groupSize, bits: bits, mode: mode, globalScale: globalScale)
    }

    public func reverted() -> Module {
        QALoRASwitchMath.buildQuantizedSwitch(snapshot, source: self, biases: snapshot.biases)
    }

    public override func callAsFunction(_ x: MLXArray, _ indices: MLXArray, sortedIndices: Bool = false) -> MLXArray {
        let params = QALoRASwitchMath.parameters(of: self)
        let baseInput = params["scales"].map { QALoRASwitchMath.quantizedForwardInput(x, scales: $0) } ?? x
        let baseOut = super.callAsFunction(baseInput, indices, sortedIndices: sortedIndices)
        guard loraEnabled else { return baseOut }
        let delta = QALoRASwitchMath.forwardDelta(SwitchForwardInputs(
            x: baseInput, indices: indices, sortedIndices: sortedIndices,
            loraA: loraA, loraB: loraB, groupSize: 1, scale: scale, scaleScalar: scaleScalar
        ))
        let out = baseOut + BasisLayerSupport.castIfNeeded(delta, to: baseOut.dtype)
        guard let magnitude else { return out }
        return SwitchSpectralMath.applyDoRAScale(
            out: out, context: DoRASwitchContext(baseWeight: currentResidualDense(), indices: indices, a: loraA, b: loraB, scale: scale, magnitude: magnitude, bias: snapshot.bias)
        )
    }

    private func currentResidualDense() -> MLXArray {
        let params = QALoRASwitchMath.parameters(of: self)
        guard let w = params["weight"], let s = params["scales"] else {
            return QALoRASwitchMath.dequantizeSwitch(self, snapshot: snapshot)
        }
        return UniversalSourceReader.dequantizeSwitchLinear(self, weight: w, scales: s, biases: params["biases"], dtype: .float32)
    }

    public init(switchLinear: QuantizedSwitchLinear, config: MoEHybridPEFTConfig) throws(BasaltError) {
        let shape = try QALoRASwitchMath.shape(of: switchLinear)
        let resolvedScale = try config.validate(prefix: "moe_hybrid_peft")
        let snap = try QALoRASwitchMath.snapshot(of: switchLinear, shape: shape)
        let factors = try SwitchSpectralMath.prepareFactors(layer: switchLinear, shape: shape, config: config, scale: resolvedScale)
        guard let resS = factors.residualScales else {
            throw .invalidRequestStructure(details: "moe_hybrid_peft: quantized switch residual missing scales")
        }
        self.switchShape = shape; self.scale = resolvedScale; self.isDoRA = factors.isDoRA
        self.scaleScalar = BasisLayerSupport.makeScaleScalar(resolvedScale, dtype: factors.a.dtype)
        self.snapshot = snap; self._loraA.wrappedValue = factors.a; self._loraB.wrappedValue = factors.b
        self._magnitude.wrappedValue = factors.magnitude
        super.init(weight: factors.residualWeight, scales: resS, biases: factors.residualBiases, bias: snap.bias, inputDims: shape.inputDims, outputDims: shape.outputDims, numExperts: shape.numExperts, groupSize: switchLinear.groupSize, bits: switchLinear.bits, mode: switchLinear.mode, globalScale: factors.residualGlobalScale)
        train(switchLinear.training)
        freeze()
    }
}

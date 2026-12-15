import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

package protocol LAMQBaseLinear: UnaryLayer {
    var inFeatures: Int { get }
    var outFeatures: Int { get }
}

extension LAMQTrellisLinear: LAMQBaseLinear {}
extension QTIPLinear: LAMQBaseLinear {}

package enum LAMQBaseCodec {
    case dense(Linear)
    case quantized(QuantizedLinear)
    case trellis(LAMQTrellisLinear)
    case qtip(QTIPLinear)
    case custom(any LAMQBaseLinear)

    package init(_ base: any UnaryLayer) throws(BasaltError) {
        guard !(base is LAMQLoRALinear) else {
            throw .invalidRequestStructure(details: "lamq lora: cannot wrap an existing LAMQLoRALinear")
        }
        if let trellis = base as? LAMQTrellisLinear { self = .trellis(trellis) }
        else if let qtip = base as? QTIPLinear { self = .qtip(qtip) }
        else if let custom = base as? any LAMQBaseLinear { self = .custom(custom) }
        else if let quantized = base as? QuantizedLinear { self = .quantized(quantized) }
        else if let linear = base as? Linear { self = .dense(linear) }
        else { throw .invalidRequestStructure(details: "lamq lora: unsupported base layer \(type(of: base))") }
        let dims = self.dimensions
        guard dims.inFeatures > 0, dims.outFeatures > 0 else {
            throw .invalidRequestStructure(details: "lamq lora: invalid base dimensions \(dims.outFeatures)x\(dims.inFeatures)")
        }
    }

    package var module: Module { unaryLayer }

    package var unaryLayer: any UnaryLayer {
        switch self {
        case .dense(let linear): linear
        case .quantized(let quantized): quantized
        case .trellis(let trellis): trellis
        case .qtip(let qtip): qtip
        case .custom(let custom): custom
        }
    }

    package var dimensions: (outFeatures: Int, inFeatures: Int) {
        switch self {
        case .dense(let linear): linear.shape
        case .quantized(let quantized): quantized.shape
        case .trellis(let trellis): (trellis.outFeatures, trellis.inFeatures)
        case .qtip(let qtip): (qtip.outFeatures, qtip.inFeatures)
        case .custom(let custom): (custom.outFeatures, custom.inFeatures)
        }
    }

    package var computeDType: DType {
        switch self {
        case .dense(let linear): PEFTLoRAReader.computeType(of: linear)
        case .quantized(let quantized): PEFTLoRAReader.computeType(of: quantized)
        case .trellis(let trellis): trellis.scales.dtype.isFloatingPoint ? trellis.scales.dtype : .float16
        case .qtip(let qtip): qtip.rowScales.dtype.isFloatingPoint ? qtip.rowScales.dtype : .float16
        case .custom(let custom): custom.parameters().flattened().first { $0.1.dtype.isFloatingPoint }?.1.dtype ?? .float32
        }
    }

    package func call(_ x: MLXArray) -> MLXArray { unaryLayer(x) }
    package func freezeBase() { module.freeze(recursive: false) }
}

package struct LAMQLoRAConfig: Sendable, Equatable {
    package var rank: Int
    package var alpha: Float
    package var useRSLoRA: Bool
    package var dropout: Float
    package var scaleOverride: Float?
    package var dtype: DType

    package init(rank: Int = 8, alpha: Float = 16.0, useRSLoRA: Bool = false, dropout: Float = 0.0, scaleOverride: Float? = nil, dtype: DType = .float32) {
        self.rank = rank; self.alpha = alpha; self.useRSLoRA = useRSLoRA; self.dropout = dropout; self.scaleOverride = scaleOverride; self.dtype = dtype
    }

    package static func effectiveScale(alpha: Float, rank: Int, useRSLoRA: Bool) -> Float {
        alpha / (useRSLoRA ? Float(max(1, rank)).squareRoot() : Float(max(1, rank)))
    }

    package var resolvedScale: Float {
        scaleOverride ?? Self.effectiveScale(alpha: alpha, rank: rank, useRSLoRA: useRSLoRA)
    }

    package func validate(prefix: String = "lamq lora") throws(BasaltError) {
        guard rank >= 1 else { throw .invalidRequestStructure(details: "\(prefix): rank must be positive, got \(rank)") }
        guard (0.0 ..< 1.0).contains(dropout) else {
            throw .invalidRequestStructure(details: "\(prefix): dropout must be in [0, 1), got \(dropout)")
        }
        if let scaleOverride {
            guard scaleOverride.isFinite else { throw .invalidRequestStructure(details: "\(prefix): scaleOverride must be finite") }
        } else {
            guard alpha.isFinite, alpha > 0 else {
                throw .invalidRequestStructure(details: "\(prefix): alpha must be finite and positive, got \(alpha)")
            }
        }
        guard dtype.isFloatingPoint else { throw .invalidRequestStructure(details: "\(prefix): dtype must be floating point") }
    }
}

package struct LAMQQuantizedDelta {
    package let inFeatures, outFeatures, rank, groupSize: Int
    package let aCodes, aScales, aBiases: MLXArray
    package let bCodes, bScales, bBiases: MLXArray

    package static func quantize(loraA: MLXArray, loraB: MLXArray, groupSize: Int = 64) throws(BasaltError) -> LAMQQuantizedDelta {
        guard loraA.ndim == 2, loraB.ndim == 2 else {
            throw .invalidRequestStructure(details: "lamq q8: loraA and loraB must be 2D tensors")
        }
        let (inFeatures, rank, outFeatures) = (loraA.dim(0), loraA.dim(1), loraB.dim(1))
        guard inFeatures > 0, rank > 0, outFeatures > 0, loraB.dim(0) == rank, groupSize >= 1 else {
            throw .invalidRequestStructure(details: "lamq q8: incompatible shapes loraA=\(loraA.shape) loraB=\(loraB.shape)")
        }
        let effGroup = resolveGroupSize(inFeatures: inFeatures, requested: groupSize)
        let aQ = quantizeLastAxis(loraA.T.asType(.float32).reshaped([rank, inFeatures / effGroup, effGroup]))
        let bQ = quantizeLastAxis(loraB.T.asType(.float32))
        let aCodes = aQ.codes.reshaped([rank, inFeatures])
        eval(aCodes, aQ.scales, aQ.biases, bQ.codes, bQ.scales, bQ.biases)
        return LAMQQuantizedDelta(
            inFeatures: inFeatures, outFeatures: outFeatures, rank: rank, groupSize: effGroup,
            aCodes: aCodes, aScales: aQ.scales, aBiases: aQ.biases,
            bCodes: bQ.codes, bScales: bQ.scales, bBiases: bQ.biases
        )
    }

    private static func resolveGroupSize(inFeatures: Int, requested: Int) -> Int {
        let target = max(1, requested)
        if inFeatures.isMultiple(of: target) { return target }
        return [64, 32, 16, 8, 4, 2].first { $0 <= target && inFeatures.isMultiple(of: $0) } ?? inFeatures
    }

    private static func quantizeLastAxis(_ tensor: MLXArray) -> (codes: MLXArray, scales: MLXArray, biases: MLXArray) {
        let lo = tensor.min(axis: -1, keepDims: true)
        let hi = tensor.max(axis: -1, keepDims: true)
        let scale = maximum((hi - lo) / Float(255.0), Float(1e-12))
        let codes = clip(round((tensor - lo) / scale), min: Float(0.0), max: Float(255.0)).asType(.uint8)
        return (codes, scale, lo)
    }

    package func dequantizeA() -> MLXArray {
        let q = aCodes.reshaped([rank, inFeatures / groupSize, groupSize]).asType(.float32)
        return (q * aScales + aBiases).reshaped([rank, inFeatures]).T
    }

    package func dequantizeB() -> MLXArray { (bCodes.asType(.float32) * bScales + bBiases).T }

    package func deltaFloat32(for x: MLXArray, signedScale: Float = 1.0) -> MLXArray {
        let x32 = x.dtype == .float32 ? x : x.asType(.float32)
        let proj = matmul(matmul(x32, dequantizeA()), dequantizeB())
        return signedScale == 1.0 ? proj : (MLXArray(signedScale, dtype: .float32) * proj)
    }
}

package struct LAMQLoRAEntry {
    package enum Payload {
        case dense(loraA: MLXArray, loraB: MLXArray)
        case quantized(LAMQQuantizedDelta)
    }

    package let payload: Payload
    package let signedScale: Float

    package init(loraA: MLXArray, loraB: MLXArray, signedScale: Float = 1.0) { self.payload = .dense(loraA: loraA, loraB: loraB); self.signedScale = signedScale }
    package init(quantizedDelta: LAMQQuantizedDelta, signedScale: Float = 1.0) { self.payload = .quantized(quantizedDelta); self.signedScale = signedScale }
    private init(payload: Payload, signedScale: Float) { self.payload = payload; self.signedScale = signedScale }

    package static func quantizedQ8(
        loraA: MLXArray, loraB: MLXArray, signedScale: Float = 1.0, groupSize: Int = 64
    ) throws(BasaltError) -> LAMQLoRAEntry {
        LAMQLoRAEntry(quantizedDelta: try LAMQQuantizedDelta.quantize(loraA: loraA, loraB: loraB, groupSize: groupSize), signedScale: signedScale)
    }

    package static func fromPEFT(loraA: MLXArray, loraB: MLXArray, signedScale: Float = 1.0) -> LAMQLoRAEntry {
        LAMQLoRAEntry(loraA: loraA.T, loraB: loraB.T, signedScale: signedScale)
    }

    package var is2D: Bool {
        switch payload {
        case .dense(let a, let b): a.ndim == 2 && b.ndim == 2
        case .quantized: true
        }
    }

    package var inFeatures: Int {
        switch payload {
        case .dense(let a, _): a.ndim >= 1 ? a.dim(0) : 0
        case .quantized(let q): q.inFeatures
        }
    }

    package var outFeatures: Int {
        switch payload {
        case .dense(_, let b): b.ndim >= 2 ? b.dim(1) : 0
        case .quantized(let q): q.outFeatures
        }
    }

    package var rank: Int {
        switch payload {
        case .dense(let a, let b): (a.ndim == 2 && b.ndim == 2 && a.dim(1) == b.dim(0)) ? a.dim(1) : 0
        case .quantized(let q): q.rank
        }
    }
}

extension LAMQLoRAEntry {

    package func scaled(by multiplier: Float) -> LAMQLoRAEntry { LAMQLoRAEntry(payload: payload, signedScale: signedScale * multiplier) }

    package func quantized(groupSize: Int = 64) throws(BasaltError) -> LAMQLoRAEntry {
        switch payload {
        case .quantized: self
        case .dense(let a, let b): LAMQLoRAEntry(quantizedDelta: try LAMQQuantizedDelta.quantize(loraA: a, loraB: b, groupSize: groupSize), signedScale: signedScale)
        }
    }

    package func deltaFloat32(for x32: MLXArray) -> MLXArray {
        switch payload {
        case .dense(let a, let b):
            let a32 = a.dtype == .float32 ? a : a.asType(.float32)
            let b32 = b.dtype == .float32 ? b : b.asType(.float32)
            let proj = matmul(matmul(x32, a32), b32)
            return signedScale == 1.0 ? proj : (MLXArray(signedScale, dtype: .float32) * proj)
        case .quantized(let q):
            return q.deltaFloat32(for: x32, signedScale: signedScale)
        }
    }

    package func toPEFTArrays() -> (loraA: MLXArray, loraB: MLXArray, scale: Float) {
        switch payload {
        case .dense(let a, let b): (a.T.asType(.float32), b.T.asType(.float32), signedScale)
        case .quantized(let q): (q.dequantizeA().T, q.dequantizeB().T, signedScale)
        }
    }
}

package struct LAMQAdapterBundle {
    package let name: String
    package let scale: Float
    package let matrices: [String: LAMQLoRAEntry]

    package init(name: String = "default", scale: Float = 1.0, matrices: [String: LAMQLoRAEntry]) {
        self.name = name; self.scale = scale; self.matrices = matrices
    }
}

package struct LAMQLoRAAttachmentStats: Sendable, Equatable {
    package let wrappedModules, attachedEntries: Int
    package let paths: [String]
}

package final class LAMQLoRALinear: Linear, LoRALayer, LAMQBaseLinear {
    package let codec: LAMQBaseCodec
    package let inFeatures, outFeatures, rank: Int
    package let alpha, scale: Float
    package let useRSLoRA, hasTrainableAdapter: Bool
    package let dropout: Dropout?
    package let entries: [LAMQLoRAEntry]
    private let initialBaseTraining: Bool
    package var loraEnabled: Bool = true

    @ParameterInfo(key: "lora_a") package var loraA: MLXArray
    @ParameterInfo(key: "lora_b") package var loraB: MLXArray

    package override var shape: (Int, Int) { (outFeatures, inFeatures) }

    package convenience init(base: any UnaryLayer, config: LAMQLoRAConfig = LAMQLoRAConfig()) throws(BasaltError) {
        try config.validate()
        self.init(codec: try LAMQBaseCodec(base), config: config, entries: [], hasTrainableAdapter: true)
    }

    package convenience init(
        base: any UnaryLayer, rank: Int = 8, alpha: Float = 16.0, useRSLoRA: Bool = false, dropout: Float = 0.0
    ) throws(BasaltError) {
        try self.init(base: base, config: LAMQLoRAConfig(rank: rank, alpha: alpha, useRSLoRA: useRSLoRA, dropout: dropout))
    }

    package convenience init(base: any UnaryLayer, entries: [LAMQLoRAEntry], dropout: Float = 0.0) throws(BasaltError) {
        guard (0.0 ..< 1.0).contains(dropout) else {
            throw .invalidRequestStructure(details: "lamq lora: dropout must be in [0, 1), got \(dropout)")
        }
        let codec = try LAMQBaseCodec(base)
        try Self.validateEntries(entries, dimensions: codec.dimensions)
        let cfg = LAMQLoRAConfig(rank: max(1, entries.first?.rank ?? 1), alpha: 1.0, dropout: dropout, scaleOverride: 1.0)
        self.init(codec: codec, config: cfg, entries: entries, hasTrainableAdapter: false)
    }

    private init(codec: LAMQBaseCodec, config: LAMQLoRAConfig, entries: [LAMQLoRAEntry], hasTrainableAdapter: Bool) {
        let (outFeatures, inFeatures) = codec.dimensions
        self.codec = codec
        self.inFeatures = inFeatures
        self.outFeatures = outFeatures
        self.rank = hasTrainableAdapter ? config.rank : (entries.first?.rank ?? 0)
        self.alpha = config.alpha
        self.scale = config.resolvedScale
        self.useRSLoRA = config.useRSLoRA
        self.dropout = config.dropout > 0 ? Dropout(p: config.dropout) : nil
        self.entries = entries
        self.hasTrainableAdapter = hasTrainableAdapter
        self.initialBaseTraining = codec.module.training
        let factors = Self.initialFactors(inFeatures: inFeatures, outFeatures: outFeatures, config: config, active: hasTrainableAdapter)
        self._loraA.wrappedValue = factors.a
        self._loraB.wrappedValue = factors.b
        super.init(weight: MLXArray.zeros([1, 1], dtype: .bfloat16), bias: nil)
        codec.freezeBase()
        freeze()
        train(initialBaseTraining)
    }

    package override func freeze(recursive: Bool = true, keys: [String]? = nil, strict: Bool = false) throws {
        let local = keys ?? filterMap(filter: Self.filterLocalParameters).flattened().map(\.0)
        let filtered = hasTrainableAdapter ? local.filter { $0 != "lora_a" && $0 != "lora_b" } : local
        try super.freeze(recursive: recursive, keys: filtered, strict: strict)
        codec.freezeBase()
    }

    package override func unfreeze(recursive: Bool = true, keys: [String]? = nil, strict: Bool = false) throws {
        try super.unfreeze(recursive: recursive, keys: keys, strict: strict)
        let lockKeys = hasTrainableAdapter ? ["weight"] : ["weight", "lora_a", "lora_b"]
        try freeze(recursive: false, keys: lockKeys, strict: false)
        codec.freezeBase()
    }

    package override func didSetTrain(_ mode: Bool) { codec.module.train(mode) }

    package override func callAsFunction(_ x: MLXArray) -> MLXArray {
        let baseOut = codec.call(x)
        guard loraEnabled, hasTrainableAdapter || !entries.isEmpty else { return baseOut }
        let d = delta(x)
        return baseOut + (d.dtype == baseOut.dtype ? d : d.asType(baseOut.dtype))
    }

    package func reverted() -> Module {
        let base = codec.module
        base.train(initialBaseTraining)
        codec.freezeBase()
        return base
    }
}

extension LAMQLoRALinear {
    private static func initialFactors(
        inFeatures: Int, outFeatures: Int, config: LAMQLoRAConfig, active: Bool
    ) -> (a: MLXArray, b: MLXArray) {
        guard active else {
            return (MLXArray.zeros([inFeatures, 0], dtype: config.dtype), MLXArray.zeros([0, outFeatures], dtype: config.dtype))
        }
        let bound = Float(1.0) / Float(max(1, inFeatures)).squareRoot()
        let a = MLXRandom.uniform(low: -bound, high: bound, [inFeatures, config.rank], dtype: .float32).asType(config.dtype)
        let b = MLXArray.zeros([config.rank, outFeatures], dtype: config.dtype)
        eval(a, b)
        return (a, b)
    }

    package func delta(_ x: MLXArray) -> MLXArray {
        let dropped = dropout.map { $0(x) } ?? x
        let inputDType = dropped.dtype
        var total: MLXArray?
        if hasTrainableAdapter {
            let xTrain = dropped.dtype == loraA.dtype ? dropped : dropped.asType(loraA.dtype)
            let proj = matmul(matmul(xTrain, loraA), loraB)
            total = (MLXArray(scale, dtype: proj.dtype) * proj).asType(.float32)
        }
        if !entries.isEmpty {
            let x32 = dropped.dtype == .float32 ? dropped : dropped.asType(.float32)
            for entry in entries where entry.signedScale != 0 {
                let piece = entry.deltaFloat32(for: x32)
                total = total.map { $0 + piece } ?? piece
            }
        }
        guard let total else { return MLXArray.zeros(Array(x.shape.dropLast()) + [outFeatures], dtype: inputDType) }
        return total.dtype == inputDType ? total : total.asType(inputDType)
    }

    package func toPEFTArrays() -> (loraA: MLXArray, loraB: MLXArray, scale: Float) {
        if !hasTrainableAdapter, entries.count == 1 { return entries[0].toPEFTArrays() }
        return (loraA.T.asType(.float32), loraB.T.asType(.float32), scale)
    }

    package func fused() -> Module {
        guard case .dense(let linear) = codec, type(of: linear) == Linear.self else { return self }
        var totalDelta: MLXArray?
        if hasTrainableAdapter {
            totalDelta = MLXArray(scale, dtype: .float32) * matmul(loraB.T.asType(.float32), loraA.T.asType(.float32))
        }
        for entry in entries where entry.signedScale != 0 {
            let peft = entry.toPEFTArrays()
            let ab = MLXArray(peft.scale, dtype: .float32) * matmul(peft.loraB, peft.loraA)
            totalDelta = totalDelta.map { $0 + ab } ?? ab
        }
        guard let totalDelta else { return Linear(weight: linear.weight, bias: linear.bias) }
        return Linear(weight: linear.weight + totalDelta.asType(linear.weight.dtype), bias: linear.bias)
    }

    fileprivate static func validateEntries(
        _ entries: [LAMQLoRAEntry], dimensions: (outFeatures: Int, inFeatures: Int), path: String = "layer"
    ) throws(BasaltError) {
        for entry in entries {
            guard entry.signedScale.isFinite, entry.is2D, entry.rank > 0,
                  entry.inFeatures == dimensions.inFeatures, entry.outFeatures == dimensions.outFeatures else {
                throw .invalidRequestStructure(
                    details: "lamq lora: invalid entry for \(path): (\(entry.inFeatures), \(entry.rank), \(entry.outFeatures)) vs (\(dimensions.inFeatures), \(dimensions.outFeatures))"
                )
            }
        }
    }
}

package enum LAMQLoRAAttacher {
    @discardableResult
    package static func attach(
        to model: Module, config: LAMQLoRAConfig = LAMQLoRAConfig(),
        targetKeys: [String]? = nil, layers: [Int]? = nil, includeLMHead: Bool = false
    ) throws(BasaltError) -> LAMQLoRAAttachmentStats {
        try config.validate()
        let targets = try discoverTargets(in: model)
        let selected = try selectTrainingTargets(from: targets, targetKeys: targetKeys, layers: layers, includeLMHead: includeLMHead)
        let updates: [(String, Module)] = try selected.map { target throws(BasaltError) in
            (target.path, try LAMQLoRALinear(base: target.codec.unaryLayer, config: config))
        }
        model.freeze(recursive: true)
        return commitUpdates(updates, attachedEntries: updates.count, in: model)
    }

    @discardableResult
    package static func attach(
        to model: Module, entriesByKey: [String: [LAMQLoRAEntry]], quantizeQ8: Bool = false, q8GroupSize: Int = 64
    ) throws(BasaltError) -> LAMQLoRAAttachmentStats {
        guard q8GroupSize >= 1, !entriesByKey.isEmpty else {
            throw .invalidRequestStructure(details: "lamq lora: entriesByKey must be non-empty and q8GroupSize >= 1")
        }
        let targets = try discoverTargets(in: model)
        let grouped = try resolveAndValidateGrouped(entriesByKey: entriesByKey, targets: targets)
        let updates = try buildEntryUpdates(grouped: grouped, quantizeQ8: quantizeQ8, q8GroupSize: q8GroupSize)
        return commitUpdates(updates, attachedEntries: grouped.reduce(0) { $0 + $1.entries.count }, in: model)
    }

    @discardableResult
    package static func attach(
        to model: Module, adapters: [LAMQAdapterBundle], quantizeQ8: Bool = false, q8GroupSize: Int = 64
    ) throws(BasaltError) -> LAMQLoRAAttachmentStats {
        guard q8GroupSize >= 1, !adapters.isEmpty else {
            throw .invalidRequestStructure(details: "lamq lora: adapters must be non-empty and q8GroupSize >= 1")
        }
        let targets = try discoverTargets(in: model)
        return try attach(to: model, entriesByKey: try mergeBundles(adapters, targets: targets), quantizeQ8: quantizeQ8, q8GroupSize: q8GroupSize)
    }

    @discardableResult
    package static func detach(from model: Module) -> [String] {
        let updates: [(String, Module)] = model.namedModules().compactMap { path, module in
            guard !path.isEmpty, let wrapper = module as? LAMQLoRALinear else { return nil }
            return (path, wrapper.reverted())
        }
        guard !updates.isEmpty else { return [] }
        PHMAdapterApplicator.updateLeafModules(in: model, updates: updates)
        model.invalidateCompiledTraces()
        return updates.map(\.0)
    }
}

private extension LAMQLoRAAttacher {
    struct Target { let path: String; let codec: LAMQBaseCodec }

    static let prefixRewrites: [(from: String, to: String)] = [
        ("", ""), ("model.language_model.", "language_model.model."), ("model.language_model.", "model."),
        ("model.", "language_model.model."), ("language_model.model.", "model."), ("language_model.", ""),
        ("", "model."), ("model.", ""), ("", "language_model."), ("", "language_model.model."),
    ]

    static func commitUpdates(_ updates: [(String, Module)], attachedEntries: Int, in model: Module) -> LAMQLoRAAttachmentStats {
        PHMAdapterApplicator.updateLeafModules(in: model, updates: updates)
        model.invalidateCompiledTraces()
        return LAMQLoRAAttachmentStats(wrappedModules: updates.count, attachedEntries: attachedEntries, paths: updates.map(\.0))
    }

    static func discoverTargets(in model: Module) throws(BasaltError) -> [Target] {
        var targets: [Target] = []
        for (path, module) in model.namedModules() {
            guard !path.isEmpty else { continue }
            let base = (module as? LAMQLoRALinear)?.codec.module ?? module
            guard base is LAMQTrellisLinear || base is QTIPLinear || base is any LAMQBaseLinear || base is QuantizedLinear || base is Linear,
                  let unary = base as? any UnaryLayer else { continue }
            targets.append(Target(path: path, codec: try LAMQBaseCodec(unary)))
        }
        return targets
    }

    static func selectTrainingTargets(
        from targets: [Target], targetKeys: [String]?, layers: [Int]?, includeLMHead: Bool
    ) throws(BasaltError) -> [Target] {
        let layerFiltered = try filterByLayers(targets, layers: layers)
        let allowLMHead = includeLMHead || (targetKeys?.contains { $0 == "lm_head" || $0.hasSuffix(".lm_head") } == true)
        let pool = allowLMHead ? layerFiltered : layerFiltered.filter { $0.path != "lm_head" && !$0.path.hasSuffix(".lm_head") }
        guard let targetKeys else {
            guard !pool.isEmpty else { throw .invalidRequestStructure(details: "lamq lora: no wrappable linear layers found") }
            return pool
        }
        guard !targetKeys.isEmpty else { throw .invalidRequestStructure(details: "lamq lora: targetKeys must not be empty") }
        var selectedPaths: Set<String> = []
        for rawKey in targetKeys {
            let matches = matchTargets(rawKey: rawKey, in: pool)
            guard !matches.isEmpty else { throw .invalidRequestStructure(details: "lamq lora: target key '\(rawKey)' matched 0 modules") }
            for item in matches { selectedPaths.insert(item.path) }
        }
        return pool.filter { selectedPaths.contains($0.path) }
    }

    static func filterByLayers(_ targets: [Target], layers: [Int]?) throws(BasaltError) -> [Target] {
        guard let layers else { return targets }
        guard !layers.isEmpty, layers.allSatisfy({ $0 >= 0 }) else {
            throw .invalidRequestStructure(details: "lamq lora: layer indices must be non-empty and non-negative")
        }
        let allowed = Set(layers)
        let filtered = targets.filter { layerIndex(in: $0.path).map { allowed.contains($0) } ?? false }
        guard !filtered.isEmpty else { throw .invalidRequestStructure(details: "lamq lora: no layers matched indices \(layers)") }
        return filtered
    }

    static func layerIndex(in path: String) -> Int? {
        let parts = path.split(separator: ".")
        return parts.indices.dropLast().first { parts[$0] == "layers" }.flatMap { Int(parts[$0 + 1]) }
    }

    static func matchTargets(rawKey: String, in targets: [Target]) -> [Target] {
        let normalized = rawKey.hasPrefix("base_model.model.") ? String(rawKey.dropFirst("base_model.model.".count)) : rawKey
        let byPath = Dictionary(targets.map { ($0.path, $0) }, uniquingKeysWith: { first, _ in first })
        for rewrite in prefixRewrites where normalized.hasPrefix(rewrite.from) {
            if let hit = byPath[rewrite.to + normalized.dropFirst(rewrite.from.count)] { return [hit] }
        }
        return targets.filter { $0.path == normalized || $0.path.hasSuffix("." + normalized) }
    }

    static func mergeBundles(_ adapters: [LAMQAdapterBundle], targets: [Target]) throws(BasaltError) -> [String: [LAMQLoRAEntry]] {
        var merged: [String: [LAMQLoRAEntry]] = [:]
        for bundle in adapters {
            guard bundle.scale.isFinite, !bundle.matrices.isEmpty else {
                throw .invalidRequestStructure(details: "lamq lora: adapter '\(bundle.name)' is empty or has non-finite scale")
            }
            for (rawKey, entry) in bundle.matrices {
                let target = try resolveSingleTarget(rawKey: rawKey, in: targets)
                merged[target.path, default: []].append(entry.scaled(by: bundle.scale))
            }
        }
        return merged
    }

    static func resolveAndValidateGrouped(
        entriesByKey: [String: [LAMQLoRAEntry]], targets: [Target]
    ) throws(BasaltError) -> [(target: Target, entries: [LAMQLoRAEntry])] {
        var order: [String] = []
        var grouped: [String: (target: Target, entries: [LAMQLoRAEntry])] = [:]
        for (rawKey, entries) in entriesByKey {
            guard !entries.isEmpty else { throw .invalidRequestStructure(details: "lamq lora: empty entry list for '\(rawKey)'") }
            let target = try resolveSingleTarget(rawKey: rawKey, in: targets)
            try LAMQLoRALinear.validateEntries(entries, dimensions: target.codec.dimensions, path: target.path)
            if grouped[target.path] == nil {
                order.append(target.path)
                grouped[target.path] = (target, entries)
            } else {
                grouped[target.path]?.entries.append(contentsOf: entries)
            }
        }
        return order.compactMap { grouped[$0] }
    }

    static func resolveSingleTarget(rawKey: String, in targets: [Target]) throws(BasaltError) -> Target {
        let matches = matchTargets(rawKey: rawKey, in: targets)
        guard matches.count == 1, let match = matches.first else {
            let reason = matches.isEmpty ? "matched 0 modules" : "ambiguous key matched \(matches.count) modules"
            throw .invalidRequestStructure(details: "lamq lora: key '\(rawKey)' \(reason)")
        }
        return match
    }

    static func buildEntryUpdates(
        grouped: [(target: Target, entries: [LAMQLoRAEntry])], quantizeQ8: Bool, q8GroupSize: Int
    ) throws(BasaltError) -> [(String, Module)] {
        try grouped.map { item throws(BasaltError) in
            let finalEntries: [LAMQLoRAEntry] = if quantizeQ8 {
                try item.entries.map { entry throws(BasaltError) in try entry.quantized(groupSize: q8GroupSize) }
            } else {
                item.entries
            }
            return (item.target.path, try LAMQLoRALinear(base: item.target.codec.unaryLayer, entries: finalEntries))
        }
    }
}

import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

public enum Inkling2NeutrinoRuntimeError: Error, Sendable, Equatable, CustomStringConvertible {
    case invalidGeometry(String), invalidLayerIndex(Int, maxLayers: Int), duplicateMappedTensor(String)
    case unsupportedDType(name: String, dtype: String), invalidTensorShape(name: String, shape: [Int], expected: String)
    case nonFiniteTensor(String), nonOrthogonalRotation(maxError: Float, tolerance: Float), singularInputScale(String)
    case eoraOutsideLoopedCore(layer: Int, coreStart: Int, coreEnd: Int), incompleteEoRAPair(layer: Int, projection: String)
    case missingTap(visit: Int), tapLayerMismatch(visit: Int, expectedLayer: Int, actualLayer: Int)
    case unsupportedBaseLinear(String), draftBridgeFailure(String)

    public var description: String {
        switch self {
        case .invalidGeometry(let reason): "Neutrino runtime invalid geometry: \(reason)"
        case .invalidLayerIndex(let layer, let max): "Neutrino layer index \(layer) outside 0..<\(max)"
        case .duplicateMappedTensor(let name): "Neutrino duplicate mapped tensor '\(name)'"
        case .unsupportedDType(let name, let dtype): "Neutrino tensor '\(name)' unsupported dtype \(dtype)"
        case .invalidTensorShape(let name, let shape, let exp): "Neutrino tensor '\(name)' shape \(shape) != \(exp)"
        case .nonFiniteTensor(let name): "Neutrino tensor '\(name)' contains NaN or Inf"
        case .nonOrthogonalRotation(let err, let tol): "Neutrino rotation Q non-orthogonal: err \(err) > \(tol)"
        case .singularInputScale(let name): "Neutrino input scale '\(name)' contains zero"
        case .eoraOutsideLoopedCore(let layer, let s, let e): "Neutrino EoRA layer \(layer) outside core \(s)..<\(e)"
        case .incompleteEoRAPair(let layer, let proj): "Neutrino incomplete EoRA pair at layer \(layer) \(proj)"
        case .missingTap(let visit): "Neutrino missing captured tap at visit \(visit)"
        case .tapLayerMismatch(let v, let exp, let act): "Neutrino tap visit \(v) expected layer \(exp), got \(act)"
        case .unsupportedBaseLinear(let reason): "Neutrino unsupported base linear: \(reason)"
        case .draftBridgeFailure(let reason): "Neutrino draft bridge failed: \(reason)"
        }
    }
}

public struct Inkling2NeutrinoGeometry: Sendable, Codable, Equatable {
    public let numLayers: Int, hiddenSize: Int, loopCoreStart: Int, loopCoreEnd: Int, loopPasses: Int, numExperts: Int

    public init(numLayers: Int, hiddenSize: Int, loopCoreStart: Int, loopCoreEnd: Int, loopPasses: Int, numExperts: Int) {
        (self.numLayers, self.hiddenSize, self.loopCoreStart) = (numLayers, hiddenSize, loopCoreStart)
        (self.loopCoreEnd, self.loopPasses, self.numExperts) = (loopCoreEnd, loopPasses, numExperts)
    }

    init(configuration: Inkling2Configuration) {
        self.init(
            numLayers: configuration.layers, hiddenSize: configuration.hiddenSize,
            loopCoreStart: configuration.loop?.coreStart ?? 0, loopCoreEnd: configuration.loop?.coreEnd ?? 0,
            loopPasses: configuration.loop?.numPasses ?? 1, numExperts: configuration.experts
        )
    }

    public init(model: Inkling2Model) { self.init(configuration: model.config) }

    public static let neutrino2 = Inkling2NeutrinoGeometry(
        numLayers: 24, hiddenSize: 2304, loopCoreStart: 6, loopCoreEnd: 18, loopPasses: 3, numExperts: 128
    )

    public var coreRange: Range<Int> { loopCoreStart ..< loopCoreEnd }
    public var coreExitLayer: Int { loopCoreEnd - 1 }
    public var totalVisits: Int { numLayers + max(0, loopPasses - 1) * max(0, loopCoreEnd - loopCoreStart) }
    public var coreExitTapVisits: [Int] {
        let len = max(0, loopCoreEnd - loopCoreStart)
        return len > 0 && loopPasses > 0 ? (1 ... loopPasses).map { loopCoreStart + $0 * len - 1 } : []
    }
    public var fourTapVisitIds: [Int] { coreExitTapVisits + [totalVisits] }

    public func validated() throws(Inkling2NeutrinoRuntimeError) -> Inkling2NeutrinoGeometry {
        guard numLayers > 0, hiddenSize > 0, numExperts >= 0 else {
            throw .invalidGeometry("layers=\(numLayers), hidden=\(hiddenSize), experts=\(numExperts)")
        }
        guard loopCoreStart >= 0, loopCoreStart < loopCoreEnd, loopCoreEnd <= numLayers, loopPasses >= 1 else {
            throw .invalidGeometry("loop core \(loopCoreStart)..<\(loopCoreEnd) x \(loopPasses) invalid for \(numLayers) layers")
        }
        return self
    }
}

fileprivate enum NeutrinoTensorChecks {
    static func requireRealFloat(_ array: MLXArray, name: String) throws(Inkling2NeutrinoRuntimeError) {
        guard array.dtype == .float16 || array.dtype == .bfloat16 || array.dtype == .float32 else {
            throw .unsupportedDType(name: name, dtype: "\(array.dtype)")
        }
    }

    static func requireFinite(_ array: MLXArray, name: String) throws(Inkling2NeutrinoRuntimeError) {
        let ok = isFinite(array).all()
        eval(ok)
        guard ok.item(Bool.self) else { throw .nonFiniteTensor(name) }
    }

    static func parseLayerKey(_ key: String) -> (layer: Int, suffix: String)? {
        for prefix in ["model.language_model.layers.", "model.layers.", "layers."] where key.hasPrefix(prefix) {
            let rest = key.dropFirst(prefix.count)
            guard let dot = rest.firstIndex(of: "."), let idx = Int(rest[..<dot]) else { return nil }
            let suffix = String(rest[rest.index(after: dot)...])
            return suffix.isEmpty ? nil : (idx, suffix)
        }
        if key.hasPrefix("L") {
            let rest = key.dropFirst()
            guard let dot = rest.firstIndex(of: "."), let idx = Int(rest[..<dot]) else { return nil }
            let suffix = String(rest[rest.index(after: dot)...])
            return suffix.isEmpty ? nil : (idx, suffix)
        }
        if key.hasPrefix("router_bias."), let idx = Int(key.dropFirst("router_bias.".count)) { return (idx, "router_bias") }
        return nil
    }
}

public struct Inkling2NeutrinoSideMappingResult {
    public let weights: [String: MLXArray], mappedSideCount: Int, mappedRouterBiasLayers: [Int], skippedKeys: [String]
}

public enum Inkling2NeutrinoSideMapper {
    public static let textPrefix = "model.language_model."

    private struct SideAccumulator {
        var weights: [String: MLXArray] = [:]
        var messageQueries: [Int: MLXArray] = [:]
        var routerBiasLayers: Set<Int> = []
    }

    private static let rootAliases: [String: String] = [
        "embed.weight": textPrefix + "embed_tokens.weight", "embed_tokens.weight": textPrefix + "embed_tokens.weight",
        "model.embed.weight": textPrefix + "embed_tokens.weight", "model.embed_tokens.weight": textPrefix + "embed_tokens.weight",
        textPrefix + "embed_tokens.weight": textPrefix + "embed_tokens.weight",
        "embed_norm.weight": textPrefix + "embed_norm.weight", "model.embed_norm.weight": textPrefix + "embed_norm.weight",
        textPrefix + "embed_norm.weight": textPrefix + "embed_norm.weight",
        "norm.weight": textPrefix + "norm.weight", "final_norm.weight": textPrefix + "norm.weight",
        "model.norm.weight": textPrefix + "norm.weight", textPrefix + "norm.weight": textPrefix + "norm.weight",
        "final_input.query": textPrefix + "final_input.query", "model.final_input.query": textPrefix + "final_input.query",
        textPrefix + "final_input.query": textPrefix + "final_input.query",
        "message_input.query": textPrefix + "message_input.query", "model.message_input.query": textPrefix + "message_input.query",
        textPrefix + "message_input.query": textPrefix + "message_input.query", "lm_head.weight": "lm_head.weight",
    ]

    private static let layerSimpleAliases: [String: String] = [
        "attn_input.query": "attention_input.query", "attention_input.query": "attention_input.query",
        "mlp_input.query": "mlp_input.query", "attn_norm.weight": "input_layernorm.weight",
        "input_layernorm.weight": "input_layernorm.weight", "mlp_norm.weight": "post_attention_layernorm.weight",
        "post_attention_layernorm.weight": "post_attention_layernorm.weight",
        "q_input_norm.weight": "q_input_layernorm.weight", "q_input_layernorm.weight": "q_input_layernorm.weight",
        "k_input_norm.weight": "k_input_layernorm.weight", "k_input_layernorm.weight": "k_input_layernorm.weight",
        "v_input_norm.weight": "v_input_layernorm.weight", "v_input_layernorm.weight": "v_input_layernorm.weight",
        "attn.q_scale": "self_attn.q_l2_clip.scale", "self_attn.q_l2_clip.scale": "self_attn.q_l2_clip.scale",
        "attn.r_scale": "self_attn.rel_l2_clip.scale", "self_attn.rel_l2_clip.scale": "self_attn.rel_l2_clip.scale",
        "attn.rel_proj": "self_attn.rel_logits_proj.proj", "self_attn.rel_logits_proj.proj": "self_attn.rel_logits_proj.proj",
        "attn.k_static": "self_attn.k_sconv.static_weight", "self_attn.k_sconv.static_weight": "self_attn.k_sconv.static_weight",
        "attn.v_static": "self_attn.v_sconv.static_weight", "self_attn.v_sconv.static_weight": "self_attn.v_sconv.static_weight",
        "router_weight": "mlp.gate.weight", "mlp.router_weight": "mlp.gate.weight", "mlp.gate.weight": "mlp.gate.weight",
    ]

    private static let layerConvAliases: [String: String] = [
        "attn_conv": "post_attention_convolution.conv1d.weight", "post_attention_convolution.conv1d.weight": "post_attention_convolution.conv1d.weight",
        "mlp_conv": "post_mlp_convolution.conv1d.weight", "post_mlp_convolution.conv1d.weight": "post_mlp_convolution.conv1d.weight",
        "attn.k_conv": "self_attn.k_sconv.conv1d.weight", "self_attn.k_sconv.conv1d.weight": "self_attn.k_sconv.conv1d.weight",
        "attn.v_conv": "self_attn.v_sconv.conv1d.weight", "self_attn.v_sconv.conv1d.weight": "self_attn.v_sconv.conv1d.weight",
    ]

    private static let routerBiasSuffixes: Set<String> = [
        "router_bias", "mlp.router_bias", "mlp.gate.router_bias", "mlp.gate.e_score_correction_bias",
    ]

    public static func mapTensors(
        _ raw: [String: MLXArray], geometry: Inkling2NeutrinoGeometry = .neutrino2
    ) throws(Inkling2NeutrinoRuntimeError) -> Inkling2NeutrinoSideMappingResult {
        let valid = try geometry.validated()
        var acc = SideAccumulator()
        var skipped: [String] = []
        var sideCount = 0
        for key in raw.keys.sorted() {
            guard let tensor = raw[key] else { continue }
            let isSide = key.hasPrefix("side.")
            let stripped = isSide ? String(key.dropFirst("side.".count)) : key
            if isSide, let dest = rootAliases[stripped] {
                try insertUnique(dest, value: tensor, into: &acc.weights)
                sideCount += 1
                continue
            }
            if let (layer, suffix) = NeutrinoTensorChecks.parseLayerKey(stripped),
               try mapLayerTensor(layer: layer, suffix: suffix, tensor: tensor, isSide: isSide, geometry: valid, into: &acc) {
                if isSide { sideCount += 1 }
                continue
            }
            skipped.append(key)
        }
        try finalizeMessageQueries(acc.messageQueries, geometry: valid, into: &acc.weights)
        return Inkling2NeutrinoSideMappingResult(
            weights: acc.weights, mappedSideCount: sideCount,
            mappedRouterBiasLayers: acc.routerBiasLayers.sorted(), skippedKeys: skipped
        )
    }

    private static func mapLayerTensor(
        layer: Int, suffix: String, tensor: MLXArray, isSide: Bool, geometry: Inkling2NeutrinoGeometry, into acc: inout SideAccumulator
    ) throws(Inkling2NeutrinoRuntimeError) -> Bool {
        if routerBiasSuffixes.contains(suffix) {
            guard (0 ..< geometry.numLayers).contains(layer) else { throw .invalidLayerIndex(layer, maxLayers: geometry.numLayers) }
            try NeutrinoTensorChecks.requireRealFloat(tensor, name: "L\(layer).router_bias")
            if geometry.numExperts > 0, tensor.shape != [geometry.numExperts] {
                throw .invalidTensorShape(name: "L\(layer).router_bias", shape: tensor.shape, expected: "[\(geometry.numExperts)]")
            }
            try insertUnique("\(textPrefix)layers.\(layer).mlp.gate.e_score_correction_bias", value: tensor, into: &acc.weights)
            acc.routerBiasLayers.insert(layer)
            return true
        }
        guard isSide else { return false }
        guard (0 ..< geometry.numLayers).contains(layer) else { throw .invalidLayerIndex(layer, maxLayers: geometry.numLayers) }
        let pre = "\(textPrefix)layers.\(layer)."
        if suffix == "loop_message.query" {
            guard acc.messageQueries[layer] == nil else { throw .duplicateMappedTensor("\(pre)loop_message.query") }
            acc.messageQueries[layer] = tensor
            return true
        }
        if let mapped = layerSimpleAliases[suffix] { try insertUnique(pre + mapped, value: tensor, into: &acc.weights); return true }
        if let convTarget = layerConvAliases[suffix] {
            try insertUnique(pre + convTarget, value: tensor.ndim == 2 ? tensor.expandedDimensions(axis: -1) : tensor, into: &acc.weights)
            return true
        }
        if suffix == "loop_down" || suffix == "loop_gain_forget" {
            var expanded: [String: MLXArray] = [:]
            if suffix == "loop_down" { Inkling2Checkpoint.loopDown(tensor, prefix: pre, into: &expanded) }
            else { Inkling2Checkpoint.loopGainForget(tensor, prefix: pre, into: &expanded) }
            for (k, v) in expanded.sorted(by: { $0.key < $1.key }) { try insertUnique(k, value: v, into: &acc.weights) }
            return true
        }
        try insertUnique(pre + suffix, value: tensor, into: &acc.weights)
        return true
    }

    private static func insertUnique(_ key: String, value: MLXArray, into out: inout [String: MLXArray]) throws(Inkling2NeutrinoRuntimeError) {
        guard out[key] == nil else { throw .duplicateMappedTensor(key) }
        out[key] = value
    }

    private static func finalizeMessageQueries(
        _ queries: [Int: MLXArray], geometry: Inkling2NeutrinoGeometry, into out: inout [String: MLXArray]
    ) throws(Inkling2NeutrinoRuntimeError) {
        guard !queries.isEmpty else { return }
        var rows: [MLXArray] = []
        rows.reserveCapacity(geometry.coreRange.count)
        for layer in geometry.coreRange {
            guard let row = queries[layer] else { throw .invalidGeometry("incomplete loop_message.query set: missing layer \(layer)") }
            rows.append(row)
        }
        try insertUnique(textPrefix + "message_input.query", value: stacked(rows), into: &out)
    }
}

public struct Inkling2NeutrinoBasisRotation {
    public let sg: MLXArray, qMatrix: MLXArray
    public var inFeatures: Int { sg.dim(0) }
    public var blocks: Int { qMatrix.dim(0) }

    public init(sg: MLXArray, qMatrix: MLXArray, orthogonalityTolerance: Float? = nil) throws(Inkling2NeutrinoRuntimeError) {
        try NeutrinoTensorChecks.requireRealFloat(sg, name: "sg")
        try NeutrinoTensorChecks.requireRealFloat(qMatrix, name: "Q")
        guard sg.ndim == 1, sg.dim(0) > 0 else { throw .invalidTensorShape(name: "sg", shape: sg.shape, expected: "[inFeatures]") }
        guard qMatrix.ndim == 2, qMatrix.dim(0) > 0, qMatrix.dim(0) == qMatrix.dim(1), sg.dim(0).isMultiple(of: qMatrix.dim(0)) else {
            throw .invalidTensorShape(name: "Q", shape: qMatrix.shape, expected: "[blocks, blocks] dividing \(sg.dim(0))")
        }
        try NeutrinoTensorChecks.requireFinite(sg, name: "sg")
        try NeutrinoTensorChecks.requireFinite(qMatrix, name: "Q")
        (self.sg, self.qMatrix) = (contiguous(sg), contiguous(qMatrix))
        if let tol = orthogonalityTolerance {
            guard tol.isFinite, tol >= 0 else { throw .invalidGeometry("orthogonalityTolerance \(tol)") }
            let err = orthogonalityError()
            guard err.isFinite, err <= tol else { throw .nonOrthogonalRotation(maxError: err, tolerance: tol) }
        }
    }

    public func orthogonalityError() -> Float {
        let q = qMatrix.asType(.float32)
        let diff = MLX.max(MLX.abs(matmul(q.T, q) - MLXArray.eye(blocks, dtype: .float32)))
        eval(diff)
        return diff.item(Float.self)
    }

    public func isOrthogonal(tolerance: Float = 1e-4) -> Bool {
        let err = orthogonalityError()
        return err.isFinite && err <= tolerance
    }

    public func apply(_ x: MLXArray) throws(Inkling2NeutrinoRuntimeError) -> MLXArray {
        try NeutrinoTensorChecks.requireRealFloat(x, name: "x")
        guard x.ndim >= 1, x.dim(-1) == inFeatures else { throw .invalidTensorShape(name: "x", shape: x.shape, expected: "[..., \(inFeatures)]") }
        if x.size == 0 { return x }
        return applyUnchecked(x, xF32: x.asType(.float32))
    }

    func applyUnchecked(_ x: MLXArray, xF32: MLXArray) -> MLXArray {
        let lead = Array(x.shape.dropLast())
        let scaled = xF32 * sg.asType(.float32)
        let rotated = matmul(qMatrix.asType(.float32), scaled.reshaped([-1, blocks, inFeatures / blocks])).reshaped(lead + [inFeatures])
        return x.dtype == .float32 ? rotated : rotated.asType(x.dtype)
    }

    public func applyInverse(_ y: MLXArray) throws(Inkling2NeutrinoRuntimeError) -> MLXArray {
        try NeutrinoTensorChecks.requireRealFloat(y, name: "y")
        guard y.ndim >= 1, y.dim(-1) == inFeatures else { throw .invalidTensorShape(name: "y", shape: y.shape, expected: "[..., \(inFeatures)]") }
        let sgF32 = sg.asType(.float32)
        let minAbs = MLX.abs(sgF32).min()
        eval(minAbs)
        guard minAbs.item(Float.self) > 0 else { throw .singularInputScale("sg") }
        if y.size == 0 { return y }
        let lead = Array(y.shape.dropLast())
        let unrot = matmul(qMatrix.asType(.float32).T, y.asType(.float32).reshaped([-1, blocks, inFeatures / blocks])).reshaped(lead + [inFeatures])
        let restored = unrot / sgF32
        return y.dtype == .float32 ? restored : restored.asType(y.dtype)
    }

    public func toFV51BasisRotation() -> NeutrinoFV51BasisRotation { NeutrinoFV51BasisRotation(sg: sg, qMatrix: qMatrix) }
}

public enum Inkling2NeutrinoEoRAProjection: String, Sendable, Codable, Equatable, CaseIterable {
    case qProj = "q_proj", oProj = "o_proj"
}

public struct Inkling2NeutrinoEoRAKey: Hashable, Sendable, Comparable {
    public let layerIndex: Int, projection: Inkling2NeutrinoEoRAProjection

    public init(layerIndex: Int, projection: Inkling2NeutrinoEoRAProjection) {
        (self.layerIndex, self.projection) = (layerIndex, projection)
    }

    public static func < (lhs: Self, rhs: Self) -> Bool {
        lhs.layerIndex != rhs.layerIndex ? lhs.layerIndex < rhs.layerIndex : lhs.projection.rawValue < rhs.projection.rawValue
    }
}

public struct Inkling2NeutrinoEoRAAdapter {
    public static let defaultRank = 32, defaultCoreRange = 6 ..< 18
    public let layerIndex: Int, projection: Inkling2NeutrinoEoRAProjection, eoraA: MLXArray, eoraB: MLXArray
    public var rank: Int { eoraA.dim(1) }
    public var outFeatures: Int { eoraA.dim(0) }
    public var inFeatures: Int { eoraB.dim(1) }

    public init(
        layerIndex: Int, projection: Inkling2NeutrinoEoRAProjection, eoraA: MLXArray, eoraB: MLXArray,
        coreRange: Range<Int> = Self.defaultCoreRange, expectedRank: Int? = Self.defaultRank
    ) throws(Inkling2NeutrinoRuntimeError) {
        guard coreRange.contains(layerIndex) else {
            throw .eoraOutsideLoopedCore(layer: layerIndex, coreStart: coreRange.lowerBound, coreEnd: coreRange.upperBound)
        }
        try NeutrinoTensorChecks.requireRealFloat(eoraA, name: "eora_A")
        try NeutrinoTensorChecks.requireRealFloat(eoraB, name: "eora_B")
        guard eoraA.ndim == 2, eoraB.ndim == 2, eoraA.dim(0) > 0, eoraA.dim(1) > 0, eoraB.dim(0) == eoraA.dim(1), eoraB.dim(1) > 0 else {
            throw .invalidTensorShape(name: "eora_A/B", shape: eoraA.shape + eoraB.shape, expected: "[out, r] and [r, in]")
        }
        if let expectedRank, eoraA.dim(1) != expectedRank {
            throw .invalidTensorShape(name: "eora_A", shape: eoraA.shape, expected: "[out, \(expectedRank)]")
        }
        try NeutrinoTensorChecks.requireFinite(eoraA, name: "eora_A")
        try NeutrinoTensorChecks.requireFinite(eoraB, name: "eora_B")
        (self.layerIndex, self.projection, self.eoraA, self.eoraB) = (layerIndex, projection, contiguous(eoraA), contiguous(eoraB))
    }

    public func residual(for x: MLXArray) throws(Inkling2NeutrinoRuntimeError) -> MLXArray {
        try NeutrinoTensorChecks.requireRealFloat(x, name: "x")
        guard x.ndim >= 1, x.dim(-1) == inFeatures else { throw .invalidTensorShape(name: "x", shape: x.shape, expected: "[..., \(inFeatures)]") }
        let lead = Array(x.shape.dropLast())
        guard x.size > 0 else { return MLXArray.zeros(lead + [outFeatures], dtype: x.dtype) }
        let delta = matmul(matmul(x.asType(.float32), eoraB.asType(.float32).T), eoraA.asType(.float32).T)
        return x.dtype == .float32 ? delta : delta.asType(x.dtype)
    }

    public func apply(to baseOutput: MLXArray, input x: MLXArray) throws(Inkling2NeutrinoRuntimeError) -> MLXArray {
        try NeutrinoTensorChecks.requireRealFloat(baseOutput, name: "baseOutput")
        let expected = Array(x.shape.dropLast()) + [outFeatures]
        guard baseOutput.shape == expected else { throw .invalidTensorShape(name: "baseOutput", shape: baseOutput.shape, expected: "\(expected)") }
        let combined = baseOutput.asType(.float32) + (try residual(for: x)).asType(.float32)
        return baseOutput.dtype == .float32 ? combined : combined.asType(baseOutput.dtype)
    }

    public func effectiveDenseWeight(addingTo baseWeight: MLXArray) throws(Inkling2NeutrinoRuntimeError) -> MLXArray {
        try NeutrinoTensorChecks.requireRealFloat(baseWeight, name: "baseWeight")
        guard baseWeight.shape == [outFeatures, inFeatures] else {
            throw .invalidTensorShape(name: "baseWeight", shape: baseWeight.shape, expected: "[\(outFeatures), \(inFeatures)]")
        }
        return baseWeight.asType(.float32) + matmul(eoraA.asType(.float32), eoraB.asType(.float32))
    }

    public func toFV51EoRAAdapter() -> NeutrinoFV51EoRAAdapter { NeutrinoFV51EoRAAdapter(a: eoraA, b: eoraB) }
}

public final class Inkling2NeutrinoEoRALinear: Linear {
    public let adapter: Inkling2NeutrinoEoRAAdapter, basis: Inkling2NeutrinoBasisRotation?

    public init(base: Linear, adapter: Inkling2NeutrinoEoRAAdapter, basis: Inkling2NeutrinoBasisRotation? = nil) throws(Inkling2NeutrinoRuntimeError) {
        guard !(base is any Quantized) else { throw .unsupportedBaseLinear("quantized base linears must use NeutrinoFV51Linear directly") }
        guard base.weight.shape == [adapter.outFeatures, adapter.inFeatures] else {
            throw .invalidTensorShape(name: "base.weight", shape: base.weight.shape, expected: "[\(adapter.outFeatures), \(adapter.inFeatures)]")
        }
        if let basis, basis.inFeatures != adapter.inFeatures {
            throw .invalidTensorShape(name: "basis.sg", shape: basis.sg.shape, expected: "[\(adapter.inFeatures)]")
        }
        (self.adapter, self.basis) = (adapter, basis)
        super.init(weight: stopGradient(contiguous(base.weight)), bias: base.bias.map { stopGradient(contiguous($0)) })
    }

    public override func callAsFunction(_ x: MLXArray) -> MLXArray {
        let lead = Array(x.shape.dropLast())
        guard x.size > 0 else { return MLXArray.zeros(lead + [adapter.outFeatures], dtype: x.dtype) }
        let xF32 = x.asType(.float32)
        let projectedIn = basis?.applyUnchecked(x, xF32: xF32) ?? x
        let sum = super.callAsFunction(projectedIn).asType(.float32) + matmul(matmul(xF32, adapter.eoraB.asType(.float32).T), adapter.eoraA.asType(.float32).T)
        return x.dtype == .float32 ? sum : sum.asType(x.dtype)
    }
}

public struct Inkling2NeutrinoEoRABank {
    public let coreRange: Range<Int>, adapters: [Inkling2NeutrinoEoRAKey: Inkling2NeutrinoEoRAAdapter]

    public init(coreRange: Range<Int> = Inkling2NeutrinoEoRAAdapter.defaultCoreRange, adapters: [Inkling2NeutrinoEoRAKey: Inkling2NeutrinoEoRAAdapter]) {
        (self.coreRange, self.adapters) = (coreRange, adapters)
    }

    public func adapter(layer: Int, projection: Inkling2NeutrinoEoRAProjection) -> Inkling2NeutrinoEoRAAdapter? {
        adapters[Inkling2NeutrinoEoRAKey(layerIndex: layer, projection: projection)]
    }

    public static func extract(
        from tensors: [String: MLXArray], coreRange: Range<Int> = Inkling2NeutrinoEoRAAdapter.defaultCoreRange,
        expectedRank: Int? = Inkling2NeutrinoEoRAAdapter.defaultRank
    ) throws(Inkling2NeutrinoRuntimeError) -> Inkling2NeutrinoEoRABank {
        var (aMap, bMap) = ([Inkling2NeutrinoEoRAKey: MLXArray](), [Inkling2NeutrinoEoRAKey: MLXArray]())
        for key in tensors.keys.sorted() {
            guard let parsed = try parseEoRAKey(key, coreRange: coreRange), let array = tensors[key] else { continue }
            if parsed.isA {
                guard aMap[parsed.id] == nil else { throw .duplicateMappedTensor(key) }
                aMap[parsed.id] = array
            } else {
                guard bMap[parsed.id] == nil else { throw .duplicateMappedTensor(key) }
                bMap[parsed.id] = array
            }
        }
        var built: [Inkling2NeutrinoEoRAKey: Inkling2NeutrinoEoRAAdapter] = [:]
        for id in Set(aMap.keys).union(bMap.keys).sorted() {
            guard let a = aMap[id], let b = bMap[id] else { throw .incompleteEoRAPair(layer: id.layerIndex, projection: id.projection.rawValue) }
            built[id] = try Inkling2NeutrinoEoRAAdapter(
                layerIndex: id.layerIndex, projection: id.projection, eoraA: a, eoraB: b, coreRange: coreRange, expectedRank: expectedRank
            )
        }
        return Inkling2NeutrinoEoRABank(coreRange: coreRange, adapters: built)
    }

    public func install(onto model: Inkling2Model) throws(Inkling2NeutrinoRuntimeError) {
        let layers = model.model.languageModel.layers
        var replacements: [(layerIndex: Int, key: String, module: Inkling2NeutrinoEoRALinear)] = []
        for id in adapters.keys.sorted() {
            guard let adapter = adapters[id] else { continue }
            guard (0 ..< layers.count).contains(id.layerIndex) else { throw .invalidLayerIndex(id.layerIndex, maxLayers: layers.count) }
            let attn = layers[id.layerIndex].attention
            let wrapped = try Inkling2NeutrinoEoRALinear(base: id.projection == .qProj ? attn.qProj : attn.oProj, adapter: adapter)
            replacements.append((id.layerIndex, id.projection.rawValue, wrapped))
        }
        for item in replacements {
            layers[item.layerIndex].attention.update(modules: ModuleChildren(values: [item.key: .value(item.module)]))
        }
        model.invalidateCompiledTraces()
    }

    private static func parseEoRAKey(_ rawKey: String, coreRange: Range<Int>) throws(Inkling2NeutrinoRuntimeError) -> (id: Inkling2NeutrinoEoRAKey, isA: Bool)? {
        let stripped = rawKey.hasPrefix("side.") ? String(rawKey.dropFirst("side.".count)) : rawKey
        guard let (layer, suffix) = NeutrinoTensorChecks.parseLayerKey(stripped) else { return nil }
        let lower = suffix.lowercased()
        let (isA, stem): (Bool, String)
        if lower.hasSuffix(".eora_a") { (isA, stem) = (true, String(lower.dropLast(".eora_a".count))) }
        else if lower.hasSuffix(".eora_b") { (isA, stem) = (false, String(lower.dropLast(".eora_b".count))) }
        else { return nil }
        let projection: Inkling2NeutrinoEoRAProjection
        switch stem {
        case "q", "q_proj", "attn.q", "attn.q_proj", "self_attn.q", "self_attn.q_proj": projection = .qProj
        case "o", "o_proj", "attn.o", "attn.o_proj", "self_attn.o", "self_attn.o_proj": projection = .oProj
        default: throw .invalidGeometry("unsupported EoRA projection '\(stem)'")
        }
        guard coreRange.contains(layer) else {
            throw .eoraOutsideLoopedCore(layer: layer, coreStart: coreRange.lowerBound, coreEnd: coreRange.upperBound)
        }
        return (Inkling2NeutrinoEoRAKey(layerIndex: layer, projection: projection), isA)
    }
}

public struct Inkling2NeutrinoCapturedTaps {
    public static let captureMode = "core_exit_post_l17_plus_final_norm"
    public let tapVisitIds: [Int], taps: [MLXArray], finalHidden: MLXArray, logits: MLXArray?
}

public final class Inkling2NeutrinoFourTapCollector: ForwardProbe {
    public let geometry: Inkling2NeutrinoGeometry, tapVisitIds: [Int]
    private let coreExitVisitSet: Set<Int>
    public private(set) var visitedCount = 0
    public private(set) var capturedByVisit: [Int: MLXArray] = [:]
    private var mismatchError: Inkling2NeutrinoRuntimeError?

    public init(geometry: Inkling2NeutrinoGeometry = .neutrino2) throws(Inkling2NeutrinoRuntimeError) {
        let valid = try geometry.validated()
        (self.geometry, self.tapVisitIds, self.coreExitVisitSet) = (valid, valid.fourTapVisitIds, Set(valid.coreExitTapVisits))
    }

    public func reset() { visitedCount = 0; capturedByVisit.removeAll(keepingCapacity: true); mismatchError = nil }

    public func residual(layer: Int, _ hidden: MLXArray) -> MLXArray {
        let visit = visitedCount
        visitedCount += 1
        if coreExitVisitSet.contains(visit) {
            if layer != geometry.coreExitLayer, mismatchError == nil {
                mismatchError = .tapLayerMismatch(visit: visit, expectedLayer: geometry.coreExitLayer, actualLayer: layer)
            } else { capturedByVisit[visit] = stopGradient(hidden) }
        }
        return hidden
    }

    public func recordFinalNorm(_ finalHidden: MLXArray) { capturedByVisit[geometry.totalVisits] = stopGradient(finalHidden) }

    public func assembleTaps(finalHidden: MLXArray, logits: MLXArray? = nil) throws(Inkling2NeutrinoRuntimeError) -> Inkling2NeutrinoCapturedTaps {
        if let mismatchError { throw mismatchError }
        if capturedByVisit[geometry.totalVisits] == nil { recordFinalNorm(finalHidden) }
        var ordered: [MLXArray] = []
        ordered.reserveCapacity(tapVisitIds.count)
        for visit in tapVisitIds {
            guard let tap = capturedByVisit[visit] else { throw .missingTap(visit: visit) }
            ordered.append(tap)
        }
        return Inkling2NeutrinoCapturedTaps(tapVisitIds: tapVisitIds, taps: ordered, finalHidden: finalHidden, logits: logits)
    }

    public func attentionWeights(layer _: Int, _: MLXArray) {}
    public func wantsAttention(layer _: Int) -> Bool { false }
    public func headMask(layer _: Int) -> MLXArray? { nil }
    public func routerLogits(layer _: Int, _: MLXArray) {}
    public func expertMask(layer _: Int) -> MLXArray? { nil }
}

public enum Inkling2NeutrinoRuntime {
    public static let tapCaptureMode = Inkling2NeutrinoCapturedTaps.captureMode
    public static let neutrino2TapVisitIds = [17, 29, 41, 48]
    public static let loopedCoreLayerRange = Inkling2NeutrinoEoRAAdapter.defaultCoreRange
    public static let defaultEoRARank = Inkling2NeutrinoEoRAAdapter.defaultRank

    public static func captureFourTaps(
        model: Inkling2Model, tokens: MLXArray, cache: [any KVCache]? = nil, includeLogits: Bool = true
    ) throws(Inkling2NeutrinoRuntimeError) -> Inkling2NeutrinoCapturedTaps {
        let collector = try Inkling2NeutrinoFourTapCollector(geometry: Inkling2NeutrinoGeometry(model: model))
        let output = model.model.languageModel.forward(tokens, cache: cache, capturing: [], probe: collector)
        return try collector.assembleTaps(finalHidden: output.hidden, logits: includeLogits ? model.logits(output.hidden) : nil)
    }

    public static func fusePerChannel(
        taps: [MLXArray], fuseChWeight: MLXArray, fuseChBias: MLXArray? = nil
    ) throws(Inkling2NeutrinoRuntimeError) -> MLXArray {
        guard let first = taps.first else { throw .invalidGeometry("fusePerChannel requires at least one tap") }
        guard first.ndim == 2 || first.ndim == 3, first.shape.allSatisfy({ $0 > 0 }) else {
            throw .invalidTensorShape(name: "taps[0]", shape: first.shape, expected: "[L, H] or [B, L, H]")
        }
        let hidden = first.dim(-1)
        for (idx, tap) in taps.enumerated() {
            guard tap.shape == first.shape else { throw .invalidTensorShape(name: "taps[\(idx)]", shape: tap.shape, expected: "\(first.shape)") }
            try NeutrinoTensorChecks.requireRealFloat(tap, name: "taps[\(idx)]")
        }
        try validateFuseWeight(fuseChWeight, name: "fuse_ch_weight", expectedShape: [taps.count, hidden])
        if let fuseChBias { try validateFuseWeight(fuseChBias, name: "fuse_ch_bias", expectedShape: [hidden]) }
        let stackedTaps = MLX.stacked(taps.map { $0.asType(.float32) }, axis: 0)
        let broadcastShape = [taps.count] + Array(repeating: 1, count: first.ndim - 1) + [hidden]
        var fused = (stackedTaps * fuseChWeight.asType(.float32).reshaped(broadcastShape)).sum(axis: 0)
        if let fuseChBias { fused = fused + fuseChBias.asType(.float32) }
        return first.dtype == .float32 ? fused : fused.asType(first.dtype)
    }

    private static func validateFuseWeight(_ tensor: MLXArray, name: String, expectedShape: [Int]) throws(Inkling2NeutrinoRuntimeError) {
        try NeutrinoTensorChecks.requireRealFloat(tensor, name: name)
        guard tensor.shape == expectedShape else { throw .invalidTensorShape(name: name, shape: tensor.shape, expected: "\(expectedShape)") }
        try NeutrinoTensorChecks.requireFinite(tensor, name: name)
    }

    public static func proposeDraftsFromCapturedTaps(
        captured: Inkling2NeutrinoCapturedTaps, tokenEmbeddings: MLXArray, draftHead: NeutrinoEagle3DraftHead,
        contextLength: Int, fuseChWeight: MLXArray? = nil, options: NeutrinoDraftRolloutOptions = NeutrinoDraftRolloutOptions()
    ) throws(Inkling2NeutrinoRuntimeError) -> NeutrinoDraftProposal {
        let fusedHidden: MLXArray
        if let fuseChWeight {
            fusedHidden = try fusePerChannel(taps: captured.taps, fuseChWeight: fuseChWeight)
        } else {
            do { fusedHidden = try draftHead.fuseTargetTaps(captured.taps) }
            catch { throw .draftBridgeFailure(error.description) }
        }
        do {
            return try draftHead.proposeDrafts(
                hiddenStates: fusedHidden, tokenEmbeddings: tokenEmbeddings, contextLength: contextLength, options: options
            )
        } catch { throw .draftBridgeFailure(error.description) }
    }
}

import Foundation
import MLX
import MLXLMCommon
import MLXNN

public class BasaltMultiLinearProjection: Module {
    @ParameterInfo(key: "weight") public var weight: MLXArray

    fileprivate init(weight: MLXArray) {
        _weight.wrappedValue = weight
        super.init()
    }

    public func callAsFunction(_ x: MLXArray, transpose: Bool = true) -> MLXArray {
        x.matmul(transpose ? weight.swappedAxes(-1, -2) : weight)
    }

    fileprivate static func checked(_ module: Module) throws(ModelFactoryError) -> BasaltMultiLinearProjection {
        guard let projection = module as? BasaltMultiLinearProjection else {
            throw .invalidConfiguration("Expected a dense or quantized Basalt multi-linear projection")
        }
        return projection
    }
}

public class BasaltMultiLinear: BasaltMultiLinearProjection, Quantizable {
    public let inputDims: Int
    public let outputDims: Int
    public let numHeads: Int

    public init(inputDims: Int, outputDims: Int, numHeads: Int) {
        self.inputDims = inputDims
        self.outputDims = outputDims
        self.numHeads = numHeads

        let scale = sqrt(1.0 / Float(inputDims))
        let weight = MLXRandom.uniform(
            low: -scale,
            high: scale,
            [numHeads, outputDims, inputDims]
        )
        super.init(weight: weight)
    }

    public func toQuantized(groupSize: Int, bits: Int, mode: QuantizationMode) -> Module {
        let layout = PackedLinearLayout(groupSize: groupSize, bits: bits, mode: mode)
        guard layout.supported, inputDims.isMultiple(of: groupSize) else { return self }
        return BasaltQuantizedMultiLinear(weight: weight, groupSize: groupSize, bits: bits, mode: mode)
    }
}

public class BasaltQuantizedMultiLinear: BasaltMultiLinearProjection, Quantized {
    public let groupSize: Int
    public let bits: Int
    public let mode: QuantizationMode

    @ParameterInfo(key: "scales") public var scales: MLXArray
    @ParameterInfo(key: "biases") public var biases: MLXArray?

    public init(weight: MLXArray, groupSize: Int, bits: Int, mode: QuantizationMode = .affine) {
        self.groupSize = groupSize
        self.bits = bits
        self.mode = mode
        let (quantizedWeight, scales, biases) = MLX.quantized(
            weight, groupSize: groupSize, bits: bits, mode: mode)
        _scales.wrappedValue = scales
        _biases.wrappedValue = biases
        super.init(weight: quantizedWeight)
        self.freeze()
    }

    public init(
        weight: MLXArray, scales: MLXArray, biases: MLXArray?, groupSize: Int, bits: Int,
        mode: QuantizationMode = .affine
    ) {
        self.groupSize = groupSize
        self.bits = bits
        self.mode = mode
        _scales.wrappedValue = scales
        _biases.wrappedValue = biases
        super.init(weight: weight)
        self.freeze()
    }

    public override func callAsFunction(_ x: MLXArray, transpose: Bool = true) -> MLXArray {
        quantizedMM(
            x, weight, scales: scales, biases: biases, transpose: transpose,
            groupSize: groupSize, bits: bits, mode: mode)
    }
}

public func callBasaltMultiLinear(
    _ module: BasaltMultiLinearProjection, _ x: MLXArray, transpose: Bool = true
) -> MLXArray {
    module(x, transpose: transpose)
}

public func callBasaltMultiLinear(
    _ module: Module, _ x: MLXArray, transpose: Bool = true
) throws(ModelFactoryError) -> MLXArray {
    try BasaltMultiLinearProjection.checked(module)(x, transpose: transpose)
}

public struct BasaltMLAConfig: Sendable, Equatable {
    public let heads: Int
    public let kvLoraRank: Int
    public let qkNopeHeadDim: Int
    public let qkRopeHeadDim: Int
    public let vHeadDim: Int
    public let scale: Float

    public init(
        heads: Int, kvLoraRank: Int, qkNopeHeadDim: Int, qkRopeHeadDim: Int, vHeadDim: Int,
        ropeScaling: [String: StringOrNumber]?
    ) {
        self.heads = heads
        self.kvLoraRank = kvLoraRank
        self.qkNopeHeadDim = qkNopeHeadDim
        self.qkRopeHeadDim = qkRopeHeadDim
        self.vHeadDim = vHeadDim
        self.scale = Self.softmaxScale(
            qkHeadDim: Self.width(qkNopeHeadDim, qkRopeHeadDim), ropeScaling: ropeScaling)
    }

    private static func width(_ lhs: Int, _ rhs: Int) -> Int {
        let (sum, overflow) = lhs.addingReportingOverflow(rhs)
        return overflow ? 0 : sum
    }

    public var qkHeadDim: Int { Self.width(qkNopeHeadDim, qkRopeHeadDim) }

    public var latentElementsPerToken: Int { Self.width(kvLoraRank, qkRopeHeadDim) }

    public static func softmaxScale(qkHeadDim: Int, ropeScaling: [String: StringOrNumber]?) -> Float {
        guard qkHeadDim > 0 else { return 0 }
        let base = pow(Float(qkHeadDim), -0.5)
        guard let mscaleAllDim = ropeScaling?["mscale_all_dim"]?.asFloat(), mscaleAllDim != 0,
            let factor = ropeScaling?["factor"]?.asFloat(), factor > 1
        else { return base }
        let mscale = 0.1 * mscaleAllDim * log(factor) + 1.0
        return base * mscale * mscale
    }

    public func validate(context: String) throws {
        let dims = [
            ("num_attention_heads", heads), ("kv_lora_rank", kvLoraRank),
            ("qk_nope_head_dim", qkNopeHeadDim), ("qk_rope_head_dim", qkRopeHeadDim),
            ("v_head_dim", vHeadDim),
        ]
        if let (name, value) = dims.first(where: { $0.1 <= 0 }) {
            throw ModelFactoryError.invalidConfiguration(
                "\(context) MLA needs a positive \(name), got \(value)")
        }
        let limit = Int(Int32.max)
        guard dims.allSatisfy({ $0.1 <= limit }), qkHeadDim <= limit / heads,
              latentElementsPerToken <= limit, qkNopeHeadDim + vHeadDim <= limit / heads else {
            throw ModelFactoryError.invalidConfiguration("\(context) MLA dimensions exceed the MLX axis limit")
        }
        guard scale.isFinite, scale > 0 else {
            throw ModelFactoryError.invalidConfiguration("\(context) MLA attention scale must be positive and finite")
        }
        guard qkRopeHeadDim.isMultiple(of: 2) else {
            throw ModelFactoryError.invalidConfiguration(
                "\(context) MLA rotates qk_rope_head_dim in pairs, got \(qkRopeHeadDim)")
        }
    }
}

public enum BasaltMLAProjections {
    case perHead(embedQ: BasaltMultiLinearProjection, unembedOut: BasaltMultiLinearProjection)
    case combined(Linear)

    public static func checkedPerHead(embedQ: Module, unembedOut: Module) throws(ModelFactoryError) -> Self {
        .perHead(
            embedQ: try BasaltMultiLinearProjection.checked(embedQ),
            unembedOut: try BasaltMultiLinearProjection.checked(unembedOut))
    }

    public func absorbQuery(_ qNope: MLXArray, _ config: BasaltMLAConfig) -> MLXArray {
        switch self {
        case .perHead(let embedQ, _): callBasaltMultiLinear(embedQ, qNope)
        case .combined(let kvB): Self.project(kvB, config, keys: true, qNope, transpose: false)
        }
    }

    public func keys(_ latent: MLXArray, _ config: BasaltMLAConfig) -> MLXArray {
        switch self {
        case .perHead(let embedQ, _): callBasaltMultiLinear(embedQ, latent, transpose: false)
        case .combined(let kvB): Self.project(kvB, config, keys: true, latent, transpose: true)
        }
    }

    public func unembed(_ x: MLXArray, _ config: BasaltMLAConfig) -> MLXArray {
        switch self {
        case .perHead(_, let unembedOut): callBasaltMultiLinear(unembedOut, x)
        case .combined(let kvB): Self.project(kvB, config, keys: false, x, transpose: true)
        }
    }

    private static let packedKeys: Set<String> = ["weight", "scales", "biases", "bias", "global_scale"]

    public func validate(_ config: BasaltMLAConfig, context: String) throws {
        try config.validate(context: context)
        switch self {
        case .combined(let kvB):
            try Self.validateCombined(kvB, config: config, context: context)
        case .perHead(let q, let out):
            guard Self.logicalShape(q) == [config.heads, config.kvLoraRank, config.qkNopeHeadDim],
                  Self.logicalShape(out) == [config.heads, config.vHeadDim, config.kvLoraRank] else {
                throw ModelFactoryError.invalidConfiguration("\(context) MLA per-head projection layout mismatch")
            }
        }
    }

    private static func logicalShape(_ projection: BasaltMultiLinearProjection) -> [Int]? {
        guard let q = projection as? BasaltQuantizedMultiLinear else {
            return projection.weight.dtype.isRealInferenceFloat ? projection.weight.shape : nil
        }
        let layout = PackedLinearLayout(groupSize: q.groupSize, bits: q.bits, mode: q.mode)
        return layout.logicalShape(q.weight, scales: q.scales, biases: q.biases)
    }

    private static func validateCombined(_ kvB: Linear, config: BasaltMLAConfig, context: String) throws {
        func refuse(_ reason: String) -> any Error {
            ModelFactoryError.invalidConfiguration("\(context): \(reason)")
        }
        let extra = Set(kvB.parameters().flattened().map(\.0)).subtracting(Self.packedKeys)
        guard extra.isEmpty else {
            throw refuse(
                "kv_b_proj is a \(type(of: kvB)) carrying \(extra.sorted()); the latent forms slice only the packed weight, scales and biases of a Linear or QuantizedLinear")
        }
        guard kvB.bias == nil else { throw refuse("kv_b_proj has a bias, which the latent forms cannot fold") }
        let expected = [config.heads * (config.qkNopeHeadDim + config.vHeadDim), config.kvLoraRank]
        if let q = kvB as? QuantizedLinear {
            guard q.globalScale == nil else {
                throw refuse("kv_b_proj carries an NVFP4 global_scale, which the per-head slices do not apply")
            }
            let layout = PackedLinearLayout(groupSize: q.groupSize, bits: q.bits, mode: q.mode)
            guard layout.logicalShape(q.weight, scales: q.scales, biases: q.biases) == expected else {
                throw refuse("kv_b_proj packed layout does not match \(expected)")
            }
        } else if !kvB.weight.dtype.isRealInferenceFloat || kvB.weight.shape != expected {
            throw refuse("kv_b_proj requires a floating-point matrix with shape \(expected)")
        }
    }

    private static func project(
        _ kvB: Linear, _ config: BasaltMLAConfig, keys: Bool, _ x: MLXArray, transpose: Bool
    ) -> MLXArray {
        let nope = config.qkNopeHeadDim
        let rows = keys ? 0 ..< nope : nope ..< nope + config.vHeadDim
        func perHead(_ array: MLXArray) -> MLXArray {
            array.reshaped(config.heads, nope + config.vHeadDim, -1)[0..., rows, 0...]
        }
        if let quantized = kvB as? QuantizedLinear {
            return quantizedMM(
                x, perHead(quantized.weight), scales: perHead(quantized.scales),
                biases: quantized.biases.map(perHead), transpose: transpose,
                groupSize: quantized.groupSize, bits: quantized.bits, mode: quantized.mode)
        }
        let weight = perHead(kvB.weight)
        return matmul(x, transpose ? weight.swappedAxes(-1, -2) : weight)
    }
}

extension BasaltMLAConfig {
    public static let absorbedQueryLimit = 64

    public func attention(
        qNope: MLXArray, qPe: MLXArray, latent: MLXArray, pe: MLXArray,
        mask: MLXFast.ScaledDotProductAttentionMaskMode, projections: BasaltMLAProjections
    ) -> MLXArray {
        qNope.dim(2) <= Self.absorbedQueryLimit
            ? absorbedAttention(
                qNope: qNope, qPe: qPe, latent: latent, pe: pe, mask: mask, projections: projections)
            : expandedAttention(
                qNope: qNope, qPe: qPe, latent: latent, pe: pe, mask: mask, projections: projections)
    }

    public func absorbedAttention(
        qNope: MLXArray, qPe: MLXArray, latent: MLXArray, pe: MLXArray,
        mask: MLXFast.ScaledDotProductAttentionMaskMode, projections: BasaltMLAProjections
    ) -> MLXArray {
        let peScores = matmul(qPe, pe.swappedAxes(-1, -2)) * scale
        let latentOut = MLXFast.scaledDotProductAttention(
            queries: projections.absorbQuery(qNope, self), keys: latent, values: latent,
            scale: scale, mask: .array(Self.masked(peScores, by: mask)))
        return projections.unembed(latentOut, self)
    }

    private static func masked(
        _ scores: MLXArray, by mask: MLXFast.ScaledDotProductAttentionMaskMode
    ) -> MLXArray {
        let allowed: MLXArray
        switch mask {
        case .causal:
            let (queries, keys) = (scores.dim(-2), scores.dim(-1))
            allowed = createCausalMask(n: queries, offset: keys - queries)
        default:
            guard let array = mask.mask else { return scores }
            guard array.dtype == .bool else { return scores + array.asType(scores.dtype) }
            allowed = array
        }
        return MLX.where(allowed, scores, MLXArray.maskFill(for: scores.dtype))
    }

    public func expandedAttention(
        qNope: MLXArray, qPe: MLXArray, latent: MLXArray, pe: MLXArray,
        mask: MLXFast.ScaledDotProductAttentionMaskMode, projections: BasaltMLAProjections
    ) -> MLXArray {
        MLXFast.scaledDotProductAttention(
            queries: concatenated([qNope, qPe], axis: -1),
            keys: expandedKeys(latent: latent, pe: pe, projections: projections),
            values: projections.unembed(latent, self), scale: scale, mask: mask)
    }

    public func expandedKeys(latent: MLXArray, pe: MLXArray, projections: BasaltMLAProjections) -> MLXArray {
        concatenated(
            [projections.keys(latent, self), repeated(pe, count: heads, axis: 1)], axis: -1)
    }
}

protocol BasaltMLAProjectionOwner: AnyObject {
    var mla: BasaltMLAConfig { get }
    var kvBProj: Linear? { get }
    var embedQ: BasaltMultiLinearProjection? { get }
    var unembedOut: BasaltMultiLinearProjection? { get }
}

extension BasaltMLAProjectionOwner {
    func validateProjections(context: String) throws {
        let projection: BasaltMLAProjections
        if let kvBProj {
            projection = .combined(kvBProj)
        } else if let embedQ, let unembedOut {
            projection = .perHead(embedQ: embedQ, unembedOut: unembedOut)
        } else {
            throw ModelFactoryError.invalidConfiguration("\(context) MLA has incomplete projections")
        }
        try projection.validate(mla, context: context)
    }
}

extension BasaltDeepseekV3Attention: BasaltMLAProjectionOwner {}
extension GigaChat4MLAAttention: BasaltMLAProjectionOwner {}
extension GigaChat35MLAAttention: BasaltMLAProjectionOwner {}

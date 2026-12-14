import Foundation
import MLX
import MLXLMCommon
import MLXNN

public class BasaltMultiLinear: Module, Quantizable {
    public let inputDims: Int
    public let outputDims: Int
    public let numHeads: Int

    @ParameterInfo(key: "weight") public var weight: MLXArray

    public init(inputDims: Int, outputDims: Int, numHeads: Int) {
        self.inputDims = inputDims
        self.outputDims = outputDims
        self.numHeads = numHeads

        let scale = sqrt(1.0 / Float(inputDims))
        _weight.wrappedValue = MLXRandom.uniform(
            low: -scale,
            high: scale,
            [numHeads, outputDims, inputDims]
        )
        super.init()
    }

    public func callAsFunction(_ x: MLXArray, transpose: Bool = true) -> MLXArray {
        x.matmul(transpose ? weight.swappedAxes(-1, -2) : weight)
    }

    public func toQuantized(groupSize: Int, bits: Int, mode: QuantizationMode) -> Module {
        guard inputDims.isMultiple(of: groupSize) else { return self }
        return BasaltQuantizedMultiLinear(weight: weight, groupSize: groupSize, bits: bits, mode: mode)
    }
}

public class BasaltQuantizedMultiLinear: Module, Quantized {
    public let groupSize: Int
    public let bits: Int
    public let mode: QuantizationMode

    @ParameterInfo(key: "weight") public var weight: MLXArray
    @ParameterInfo(key: "scales") public var scales: MLXArray
    @ParameterInfo(key: "biases") public var biases: MLXArray?

    public init(weight: MLXArray, groupSize: Int, bits: Int, mode: QuantizationMode = .affine) {
        self.groupSize = groupSize
        self.bits = bits
        self.mode = mode
        let (quantizedWeight, scales, biases) = MLX.quantized(
            weight, groupSize: groupSize, bits: bits, mode: mode)
        _weight.wrappedValue = quantizedWeight
        _scales.wrappedValue = scales
        _biases.wrappedValue = biases
        super.init()
        self.freeze()
    }

    public init(
        weight: MLXArray, scales: MLXArray, biases: MLXArray?, groupSize: Int, bits: Int,
        mode: QuantizationMode = .affine
    ) {
        self.groupSize = groupSize
        self.bits = bits
        self.mode = mode
        _weight.wrappedValue = weight
        _scales.wrappedValue = scales
        _biases.wrappedValue = biases
        super.init()
        self.freeze()
    }

    public func callAsFunction(_ x: MLXArray, transpose: Bool = true) -> MLXArray {
        quantizedMM(
            x, weight, scales: scales, biases: biases, transpose: transpose,
            groupSize: groupSize, bits: bits, mode: mode)
    }
}

public func callBasaltMultiLinear(_ module: Module, _ x: MLXArray, transpose: Bool = true) -> MLXArray {
    if let multiLinear = module as? BasaltMultiLinear {
        return multiLinear(x, transpose: transpose)
    } else if let quantized = module as? BasaltQuantizedMultiLinear {
        return quantized(x, transpose: transpose)
    } else {
        fatalError("Module must be BasaltMultiLinear or BasaltQuantizedMultiLinear")
    }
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
            qkHeadDim: qkNopeHeadDim + qkRopeHeadDim, ropeScaling: ropeScaling)
    }

    public var qkHeadDim: Int { qkNopeHeadDim + qkRopeHeadDim }

    public var latentElementsPerToken: Int { kvLoraRank + qkRopeHeadDim }

    public static func softmaxScale(qkHeadDim: Int, ropeScaling: [String: StringOrNumber]?) -> Float {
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
        guard qkRopeHeadDim.isMultiple(of: 2) else {
            throw ModelFactoryError.invalidConfiguration(
                "\(context) MLA rotates qk_rope_head_dim in pairs, got \(qkRopeHeadDim)")
        }
    }
}

public enum BasaltMLAProjections {
    case perHead(embedQ: Module, unembedOut: Module)
    case combined(Linear)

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
        switch self {
        case .perHead(let embedQ, let unembedOut):
            guard [embedQ, unembedOut].allSatisfy({
                $0 is BasaltMultiLinear || $0 is BasaltQuantizedMultiLinear
            }) else {
                throw ModelFactoryError.invalidConfiguration(
                    "\(context): embed_q and unembed_out must be BasaltMultiLinear or BasaltQuantizedMultiLinear")
            }
        case .combined(let kvB):
            try Self.validateCombined(kvB, config: config, context: context)
        }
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
        guard kvB.weight.dim(0) == config.heads * (config.qkNopeHeadDim + config.vHeadDim) else {
            throw refuse("kv_b_proj has \(kvB.weight.dim(0)) rows, not heads × (qk_nope + v)")
        }
        if let quantized = kvB as? QuantizedLinear {
            guard quantized.globalScale == nil else {
                throw refuse("kv_b_proj carries an NVFP4 global_scale, which the per-head slices do not apply")
            }
            guard config.kvLoraRank.isMultiple(of: quantized.groupSize) else {
                throw refuse("kv_lora_rank \(config.kvLoraRank) is not a multiple of the quantization group \(quantized.groupSize)")
            }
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

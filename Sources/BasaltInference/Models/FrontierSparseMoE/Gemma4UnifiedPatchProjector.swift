import BasaltCore
import Foundation
import MLX
import MLXNN

public struct Gemma4UnifiedPatchConfig: Codable, Sendable, Equatable {
    public var patchSize: Int = 16
    public var inChannels: Int = 3
    public var hiddenSize: Int = 2048
    public var spatialMergeSize: Int = 1
    public var intermediateSize: Int? = nil
    public var rmsNormEps: Float = 1e-6
    public var useLearnedPositionBias: Bool = true
    public var maxGridSize: Int = 64
    public var activation: String = "swiglu"
    public var imageTokenId: Int = 255

    public var effectivePatchSize: Int { patchSize * spatialMergeSize }
    public var patchDim: Int { effectivePatchSize * effectivePatchSize * inChannels }
    public var resolvedIntermediateSize: Int { intermediateSize ?? hiddenSize }

    public init(
        patchSize: Int = 16,
        inChannels: Int = 3,
        hiddenSize: Int = 2048,
        spatialMergeSize: Int = 1,
        intermediateSize: Int? = nil,
        activation: String = "swiglu"
    ) {
        self.patchSize = patchSize
        self.inChannels = inChannels
        self.hiddenSize = hiddenSize
        self.spatialMergeSize = spatialMergeSize
        self.intermediateSize = intermediateSize
        self.activation = activation
    }
}

extension Gemma4UnifiedPatchConfig {
    private static let supportedActivations: Set<String> = ["swiglu", "silu", "gelu", "geglu"]

    private enum CodingKeys: String, CodingKey {
        case patchSize = "patch_size"
        case inChannels = "in_channels"
        case hiddenSize = "hidden_size"
        case spatialMergeSize = "spatial_merge_size"
        case intermediateSize = "intermediate_size"
        case rmsNormEps = "rms_norm_eps"
        case useLearnedPositionBias = "use_learned_position_bias"
        case maxGridSize = "max_grid_size"
        case activation
        case imageTokenId = "image_token_id"
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        patchSize = try c.decodeIfPresent(Int.self, forKey: .patchSize) ?? 16
        inChannels = try c.decodeIfPresent(Int.self, forKey: .inChannels) ?? 3
        hiddenSize = try c.decodeIfPresent(Int.self, forKey: .hiddenSize) ?? 2048
        spatialMergeSize = try c.decodeIfPresent(Int.self, forKey: .spatialMergeSize) ?? 1
        intermediateSize = try c.decodeIfPresent(Int.self, forKey: .intermediateSize)
        rmsNormEps = try c.decodeIfPresent(Float.self, forKey: .rmsNormEps) ?? 1e-6
        useLearnedPositionBias = try c.decodeIfPresent(Bool.self, forKey: .useLearnedPositionBias) ?? true
        maxGridSize = try c.decodeIfPresent(Int.self, forKey: .maxGridSize) ?? 64
        activation = (try c.decodeIfPresent(String.self, forKey: .activation) ?? "swiglu").lowercased()
        imageTokenId = try c.decodeIfPresent(Int.self, forKey: .imageTokenId) ?? 255
    }

    public func validated(path: String = "gemma4_patch_projector") throws(BasaltError) -> Self {
        let dimsValid = patchSize > 0 && inChannels > 0 && hiddenSize > 0
            && spatialMergeSize > 0 && resolvedIntermediateSize > 0 && maxGridSize > 0
        guard dimsValid, rmsNormEps.isFinite, rmsNormEps > 0 else {
            throw .modelConfigurationInvalid(path: path, reason: "Gemma4UnifiedPatchConfig dimensions and norm eps must be positive")
        }
        guard Self.supportedActivations.contains(activation.lowercased()) else {
            throw .modelConfigurationInvalid(path: path, reason: "unsupported Gemma4UnifiedPatchConfig activation '\(activation)'")
        }
        return self
    }
}

public final class Gemma4UnifiedPatchProjector: Module {
    public let configuration: Gemma4UnifiedPatchConfig

    @ModuleInfo(key: "patch_proj") public var patchProj: Linear
    @ModuleInfo(key: "row_embed") public var rowEmbed: Embedding?
    @ModuleInfo(key: "col_embed") public var colEmbed: Embedding?
    @ModuleInfo(key: "norm") public var norm: RMSNorm
    @ModuleInfo(key: "gate_proj") public var gateProj: Linear
    @ModuleInfo(key: "up_proj") public var upProj: Linear
    @ModuleInfo(key: "down_proj") public var downProj: Linear

    public init(_ config: Gemma4UnifiedPatchConfig) throws(BasaltError) {
        let validated = try config.validated()
        self.configuration = validated
        self._patchProj.wrappedValue = Linear(validated.patchDim, validated.hiddenSize, bias: false)
        if validated.useLearnedPositionBias {
            self._rowEmbed.wrappedValue = Embedding(embeddingCount: validated.maxGridSize, dimensions: validated.hiddenSize)
            self._colEmbed.wrappedValue = Embedding(embeddingCount: validated.maxGridSize, dimensions: validated.hiddenSize)
        }
        self._norm.wrappedValue = RMSNorm(dimensions: validated.hiddenSize, eps: validated.rmsNormEps)
        self._gateProj.wrappedValue = Linear(validated.hiddenSize, validated.resolvedIntermediateSize, bias: false)
        self._upProj.wrappedValue = Linear(validated.hiddenSize, validated.resolvedIntermediateSize, bias: false)
        self._downProj.wrappedValue = Linear(validated.resolvedIntermediateSize, validated.hiddenSize, bias: false)
        super.init()
    }

    public func patchify(_ pixels: MLXArray) throws(BasaltError) -> (patches: MLXArray, gridHeight: Int, gridWidth: Int) {
        guard pixels.ndim == 4 else {
            throw .invalidRequestStructure(details: "Gemma4UnifiedPatchProjector expects 4D [B, H, W, C] pixels, got shape \(pixels.shape)")
        }
        let (batch, height, width, channels) = (pixels.dim(0), pixels.dim(1), pixels.dim(2), pixels.dim(3))
        let p = configuration.patchSize
        let m = configuration.spatialMergeSize
        let cell = configuration.effectivePatchSize
        guard batch > 0, channels == configuration.inChannels, height > 0, width > 0,
              height.isMultiple(of: cell), width.isMultiple(of: cell) else {
            throw .invalidRequestStructure(
                details: "Gemma4UnifiedPatchProjector incompatible image shape \(pixels.shape) for cell \(cell) and channels \(configuration.inChannels)"
            )
        }
        let gridHeight = height / cell
        let gridWidth = width / cell
        let grouped = pixels
            .reshaped(batch, gridHeight, m, p, gridWidth, m, p, channels)
            .transposed(0, 1, 4, 2, 5, 3, 6, 7)
            .reshaped(batch, gridHeight * gridWidth, configuration.patchDim)
        return (grouped, gridHeight, gridWidth)
    }

    public func coordinateEmbedding(gridHeight: Int, gridWidth: Int, dtype: DType = .float32) throws(BasaltError) -> MLXArray {
        guard gridHeight > 0, gridWidth > 0 else {
            throw .invalidRequestStructure(details: "Gemma4UnifiedPatchProjector grid dimensions must be positive, got (\(gridHeight), \(gridWidth))")
        }
        let sinusoidal = Self.sinusoidal2DEmbedding(
            gridHeight: gridHeight, gridWidth: gridWidth, dim: configuration.hiddenSize, dtype: dtype
        )
        guard let rowEmbed, let colEmbed else { return sinusoidal }
        let maxIdx = Int32(max(0, configuration.maxGridSize - 1))
        let rows = MLX.minimum(MLXArray(Int32(0) ..< Int32(gridHeight)), MLXArray(maxIdx))
        let cols = MLX.minimum(MLXArray(Int32(0) ..< Int32(gridWidth)), MLXArray(maxIdx))
        let rowVec = rowEmbed(rows).reshaped(gridHeight, 1, configuration.hiddenSize)
        let colVec = colEmbed(cols).reshaped(1, gridWidth, configuration.hiddenSize)
        let learned = (rowVec + colVec).reshaped(gridHeight * gridWidth, configuration.hiddenSize).asType(dtype)
        return sinusoidal + learned
    }

    public func callAsFunction(_ inputs: MLXArray, gridShape: (height: Int, width: Int)? = nil) throws(BasaltError) -> MLXArray {
        switch inputs.ndim {
        case 4:
            let (patches, gh, gw) = try patchify(inputs)
            if let gridShape, gridShape.height != gh || gridShape.width != gw {
                throw .invalidRequestStructure(
                    details: "Gemma4UnifiedPatchProjector gridShape \(gridShape) disagrees with patchified grid (\(gh), \(gw))"
                )
            }
            return try projectPatches(patches, gridHeight: gh, gridWidth: gw)
        case 2:
            guard inputs.dim(0) > 0, inputs.dim(1) == configuration.patchDim else {
                throw .invalidRequestStructure(
                    details: "Gemma4UnifiedPatchProjector expects [N, \(configuration.patchDim)], got \(inputs.shape)"
                )
            }
            let (gh, gw) = try Self.resolveGridShape(count: inputs.dim(0), override: gridShape)
            return try projectPatches(inputs.expandedDimensions(axis: 0), gridHeight: gh, gridWidth: gw).squeezed(axis: 0)
        case 3:
            guard inputs.dim(0) > 0, inputs.dim(1) > 0, inputs.dim(2) == configuration.patchDim else {
                throw .invalidRequestStructure(
                    details: "Gemma4UnifiedPatchProjector expects [B, N, \(configuration.patchDim)], got \(inputs.shape)"
                )
            }
            let (gh, gw) = try Self.resolveGridShape(count: inputs.dim(1), override: gridShape)
            return try projectPatches(inputs, gridHeight: gh, gridWidth: gw)
        default:
            throw .invalidRequestStructure(details: "Gemma4UnifiedPatchProjector unsupported input rank \(inputs.ndim)")
        }
    }

    public func splicePatchEmbeddings(
        textIds: MLXArray,
        embedTokens: Embedding,
        patchEmbeddings: MLXArray,
        imageTokenId: Int? = nil
    ) throws(BasaltError) -> MLXArray {
        try Self.splicePatchEmbeddings(
            textIds: textIds,
            embedTokens: embedTokens,
            patchEmbeddings: patchEmbeddings,
            imageTokenId: imageTokenId ?? configuration.imageTokenId
        )
    }

    private func projectPatches(_ patches: MLXArray, gridHeight: Int, gridWidth: Int) throws(BasaltError) -> MLXArray {
        let projected = patchProj(patches)
        let coords = try coordinateEmbedding(gridHeight: gridHeight, gridWidth: gridWidth, dtype: projected.dtype)
        let normed = norm(projected + coords.expandedDimensions(axis: 0))
        let gate = gateProj(normed)
        let up = upProj(normed)
        let activated: MLXArray = switch configuration.activation.lowercased() {
        case "gelu": MLXNN.gelu(gate) * up
        case "geglu": MLXNN.geluApproximate(gate) * up
        default: MLXNN.silu(gate) * up
        }
        return downProj(activated)
    }
}

extension Gemma4UnifiedPatchProjector {
    public static func splicePatchEmbeddings(
        textIds: MLXArray,
        embedTokens: Embedding,
        patchEmbeddings: MLXArray,
        imageTokenId: Int
    ) throws(BasaltError) -> MLXArray {
        guard textIds.ndim == 1 || textIds.ndim == 2 else {
            throw .invalidRequestStructure(details: "splicePatchEmbeddings expects 1D or 2D textIds, got shape \(textIds.shape)")
        }
        let ids = textIds.ndim == 1 ? textIds[.newAxis] : textIds
        let (batch, length) = (ids.dim(0), ids.dim(1))
        let textEmbeds = embedTokens(ids)
        let hiddenSize = textEmbeds.dim(-1)
        let mask = ids.asType(.int32) .== Int32(imageTokenId)
        let rowCountsTensor = mask.asType(.int32).sum(axis: -1)
        eval(rowCountsTensor)
        let rowCounts = rowCountsTensor.asArray(Int32.self).map(Int.init)
        let totalSlots = rowCounts.reduce(0, +)
        let flatPatches = try validatedFlatPatches(
            patchEmbeddings, batch: batch, hiddenSize: hiddenSize, rowCounts: rowCounts, totalSlots: totalSlots
        )
        guard totalSlots > 0 else {
            return textIds.ndim == 1 ? textEmbeds.squeezed(axis: 0) : textEmbeds
        }
        let flatMask = mask.reshaped(batch * length)
        let flatText = textEmbeds.reshaped(batch * length, hiddenSize)
        let slotIndices = MLX.maximum(cumsum(flatMask.asType(.int32), axis: 0) - MLXArray(Int32(1)), MLXArray(Int32(0)))
        let gathered = flatPatches.take(slotIndices, axis: 0).asType(textEmbeds.dtype)
        let merged = MLX.where(flatMask.expandedDimensions(axis: -1), gathered, flatText).reshaped(batch, length, hiddenSize)
        return textIds.ndim == 1 ? merged.squeezed(axis: 0) : merged
    }

    public static func sinusoidal2DEmbedding(
        gridHeight: Int, gridWidth: Int, dim: Int, dtype: DType = .float32
    ) -> MLXArray {
        guard gridHeight > 0, gridWidth > 0, dim > 0 else {
            return MLXArray.zeros([max(0, gridHeight * gridWidth), max(0, dim)], dtype: dtype)
        }
        let yDim = (dim / 2) & ~1
        let xDim = (dim - yDim) & ~1
        var parts: [MLXArray] = []
        if yDim > 0 {
            let yEmb = axisSinusoidal(length: gridHeight, dim: yDim).expandedDimensions(axis: 1)
            parts.append(broadcast(yEmb, to: [gridHeight, gridWidth, yDim]))
        }
        if xDim > 0 {
            let xEmb = axisSinusoidal(length: gridWidth, dim: xDim).expandedDimensions(axis: 0)
            parts.append(broadcast(xEmb, to: [gridHeight, gridWidth, xDim]))
        }
        let rem = dim - yDim - xDim
        if rem > 0 {
            parts.append(MLXArray.zeros([gridHeight, gridWidth, rem], dtype: .float32))
        }
        let full = parts.count == 1 ? parts[0] : concatenated(parts, axis: -1)
        return full.reshaped(gridHeight * gridWidth, dim).asType(dtype)
    }

    private static func axisSinusoidal(length: Int, dim: Int) -> MLXArray {
        let half = dim / 2
        let positions = MLXArray(Int32(0) ..< Int32(length)).asType(.float32).expandedDimensions(axis: 1)
        let steps = MLXArray(Int32(0) ..< Int32(half)).asType(.float32)
        let invFreq = MLX.exp(steps * (-Float(Foundation.log(10_000.0)) / Float(max(half, 1)))).expandedDimensions(axis: 0)
        let angles = positions * invFreq
        return concatenated([MLX.sin(angles), MLX.cos(angles)], axis: -1)
    }

    private static func validatedFlatPatches(
        _ patchEmbeddings: MLXArray,
        batch: Int,
        hiddenSize: Int,
        rowCounts: [Int],
        totalSlots: Int
    ) throws(BasaltError) -> MLXArray {
        guard patchEmbeddings.ndim == 2 || patchEmbeddings.ndim == 3, patchEmbeddings.dim(-1) == hiddenSize else {
            throw .invalidRequestStructure(
                details: "splicePatchEmbeddings expects [N, \(hiddenSize)] or [B, N, \(hiddenSize)], got \(patchEmbeddings.shape)"
            )
        }
        if patchEmbeddings.ndim == 3 {
            let perRow = patchEmbeddings.dim(1)
            guard patchEmbeddings.dim(0) == batch, rowCounts.allSatisfy({ $0 == perRow }) else {
                throw .invalidRequestStructure(
                    details: "splicePatchEmbeddings batch/token count mismatch: patch shape \(patchEmbeddings.shape) vs image token counts \(rowCounts)"
                )
            }
            return patchEmbeddings.reshaped(batch * perRow, hiddenSize)
        }
        guard patchEmbeddings.dim(0) == totalSlots else {
            throw .invalidRequestStructure(
                details: "splicePatchEmbeddings token count mismatch: \(patchEmbeddings.dim(0)) patch embeddings vs \(totalSlots) image token slots"
            )
        }
        return patchEmbeddings
    }

    private static func resolveGridShape(
        count: Int, override: (height: Int, width: Int)?
    ) throws(BasaltError) -> (height: Int, width: Int) {
        if let override {
            guard override.height > 0, override.width > 0, override.height * override.width == count else {
                throw .invalidRequestStructure(
                    details: "Gemma4UnifiedPatchProjector gridShape (\(override.height), \(override.width)) does not match patch count \(count)"
                )
            }
            return override
        }
        let root = Int(Double(count).squareRoot())
        return root * root == count ? (root, root) : (1, count)
    }
}

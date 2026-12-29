import BasaltCore
import Foundation
import MLX
import MLXNN

public struct HYV4FlashAnyResGrid: Sendable, Equatable {
    public let height: Int
    public let width: Int
    public let patchRows: Int
    public let patchCols: Int
    public let mergedRows: Int
    public let mergedCols: Int
    public let visualTokenCount: Int

    public init(
        height: Int,
        width: Int,
        patchRows: Int,
        patchCols: Int,
        mergedRows: Int,
        mergedCols: Int
    ) {
        self.height = height
        self.width = width
        self.patchRows = patchRows
        self.patchCols = patchCols
        self.mergedRows = mergedRows
        self.mergedCols = mergedCols
        self.visualTokenCount = (mergedRows > 0 && mergedCols > 0) ? mergedRows * (mergedCols + 1) : 0
    }
}

public enum HYV4FlashAnyResPlanner {
    private static let maxInputDimension = 65_536
    private static let maxAspectRatio = 200.0

    public static func plan(
        imageWidth: Int,
        imageHeight: Int,
        config: HYV4FlashVisionConfig
    ) throws(BasaltError) -> HYV4FlashAnyResGrid {
        guard imageWidth > 0, imageHeight > 0 else {
            throw .invalidRequestStructure(
                details: "hy_v4_flash vision dimensions must be positive, got \(imageWidth)x\(imageHeight)"
            )
        }
        guard imageWidth <= maxInputDimension, imageHeight <= maxInputDimension else {
            throw .invalidRequestStructure(
                details: "hy_v4_flash vision dimensions \(imageWidth)x\(imageHeight) exceed limit \(maxInputDimension)"
            )
        }
        let ratio = Double(max(imageWidth, imageHeight)) / Double(min(imageWidth, imageHeight))
        guard ratio.isFinite, ratio <= maxAspectRatio else {
            throw .invalidRequestStructure(
                details: "hy_v4_flash vision aspect ratio \(ratio) exceeds limit \(maxAspectRatio)"
            )
        }
        let bounds = try validatedUnitAndBounds(config: config)
        let widthD = Double(imageWidth)
        let heightD = Double(imageHeight)
        let longest = max(widthD, heightD)
        let scale: Double
        if longest > Double(bounds.maxSide) {
            scale = Double(bounds.maxSide) / longest
        } else if longest < Double(bounds.minSide) {
            scale = Double(bounds.minSide) / longest
        } else {
            scale = 1.0
        }
        let unitD = Double(bounds.unit)
        let alignedW = max(bounds.unit, min(bounds.maxSide, Int((widthD * scale / unitD).rounded()) * bounds.unit))
        let alignedH = max(bounds.unit, min(bounds.maxSide, Int((heightD * scale / unitD).rounded()) * bounds.unit))
        let patchRows = alignedH / config.patchSize
        let patchCols = alignedW / config.patchSize
        return HYV4FlashAnyResGrid(
            height: alignedH,
            width: alignedW,
            patchRows: patchRows,
            patchCols: patchCols,
            mergedRows: patchRows / config.spatialMergeSize,
            mergedCols: patchCols / config.spatialMergeSize
        )
    }

    public static func imageTokenSequence(
        for grid: HYV4FlashAnyResGrid,
        config: HYV4FlashVisionConfig
    ) -> [Int32] {
        let start = Int32(config.imageStartTokenId)
        let end = Int32(config.imageEndTokenId)
        guard grid.mergedRows > 0, grid.mergedCols > 0 else {
            return [start, end]
        }
        let imageToken = Int32(config.imageTokenId)
        let newlineToken = Int32(config.imageNewlineTokenId)
        var tokens: [Int32] = []
        tokens.reserveCapacity(2 + grid.mergedRows * (grid.mergedCols + 1))
        tokens.append(start)
        for _ in 0 ..< grid.mergedRows {
            for _ in 0 ..< grid.mergedCols {
                tokens.append(imageToken)
            }
            tokens.append(newlineToken)
        }
        tokens.append(end)
        return tokens
    }

    private static func validatedUnitAndBounds(
        config: HYV4FlashVisionConfig
    ) throws(BasaltError) -> (unit: Int, minSide: Int, maxSide: Int) {
        guard config.patchSize > 0, config.spatialMergeSize > 0 else {
            throw .invalidRequestStructure(
                details: "hy_v4_flash vision patchSize (\(config.patchSize)) and spatialMergeSize (\(config.spatialMergeSize)) must be positive"
            )
        }
        let (unit, overflow) = config.patchSize.multipliedReportingOverflow(by: config.spatialMergeSize)
        guard !overflow, unit > 0 else {
            throw .invalidRequestStructure(details: "hy_v4_flash vision spatial alignment stride overflowed")
        }
        guard config.minResolution > 0,
              config.maxResolution >= config.minResolution,
              config.maxResolution <= maxInputDimension else {
            throw .invalidRequestStructure(
                details: "hy_v4_flash vision resolution bounds \(config.minResolution)...\(config.maxResolution) are invalid"
            )
        }
        let maxSide = (config.maxResolution / unit) * unit
        let roundedMin = ((config.minResolution + unit - 1) / unit) * unit
        let minSide = min(maxSide, max(unit, roundedMin))
        guard maxSide >= unit, minSide >= unit else {
            throw .invalidRequestStructure(
                details: "hy_v4_flash vision maxResolution (\(config.maxResolution)) is smaller than alignment stride \(unit)"
            )
        }
        return (unit, minSide, maxSide)
    }
}

package struct HYV4FlashVisionRoPE2D: Sendable {
    package let headDim: Int
    package let ropeTheta: Float

    package init(headDim: Int, ropeTheta: Float) {
        self.headDim = headDim
        self.ropeTheta = ropeTheta
    }

    package func sinCos(rows: Int, cols: Int) -> (cos: MLXArray, sin: MLXArray) {
        let seqLen = rows * cols
        let halfDim = max(2, headDim / 2)
        let pairs = max(1, halfDim / 2)
        let exponents = (MLXArray(0 ..< pairs).asType(.float32) * Float(2)) / Float(pairs * 2)
        let invFreq = Float(1) / pow(MLXArray(ropeTheta), exponents)
        let coordsH = MLXArray(0 ..< rows).asType(.float32)
        let coordsW = MLXArray(0 ..< cols).asType(.float32)
        let gridH = MLX.broadcast(coordsH[0..., .newAxis], to: [rows, cols]).reshaped(seqLen)
        let gridW = MLX.broadcast(coordsW[.newAxis, 0...], to: [rows, cols]).reshaped(seqLen)
        let freqsH = gridH[0..., .newAxis] * invFreq[.newAxis, 0...]
        let freqsW = gridW[0..., .newAxis] * invFreq[.newAxis, 0...]
        var halfFreqs = MLX.concatenated([freqsH, freqsW], axis: -1)
        if halfFreqs.dim(-1) < halfDim {
            let pad = MLXArray.zeros([seqLen, halfDim - halfFreqs.dim(-1)], dtype: .float32)
            halfFreqs = MLX.concatenated([halfFreqs, pad], axis: -1)
        } else if halfFreqs.dim(-1) > halfDim {
            halfFreqs = halfFreqs[0..., ..<halfDim]
        }
        var angles = MLX.concatenated([halfFreqs, halfFreqs], axis: -1)
        if angles.dim(-1) < headDim {
            let pad = MLXArray.zeros([seqLen, headDim - angles.dim(-1)], dtype: .float32)
            angles = MLX.concatenated([angles, pad], axis: -1)
        }
        return (MLX.cos(angles), MLX.sin(angles))
    }

    package static func apply(_ tensor: MLXArray, cos: MLXArray, sin: MLXArray) -> MLXArray {
        let origDType = tensor.dtype
        let x = tensor.asType(.float32)
        let cosView = cos.asType(.float32)[.newAxis, .newAxis, 0..., 0...]
        let sinView = sin.asType(.float32)[.newAxis, .newAxis, 0..., 0...]
        let half = x.dim(-1) / 2
        let rotated = MLX.concatenated([-x[.ellipsis, half...], x[.ellipsis, ..<half]], axis: -1)
        return (x * cosView + rotated * sinView).asType(origDType)
    }
}

package final class HYV4FlashVisionAttention: Module {
    let numHeads: Int
    let headDim: Int
    let hiddenSize: Int
    let scale: Float

    @ModuleInfo(key: "q_proj") package var qProj: Linear
    @ModuleInfo(key: "k_proj") package var kProj: Linear
    @ModuleInfo(key: "v_proj") package var vProj: Linear
    @ModuleInfo(key: "o_proj") package var oProj: Linear

    package init(_ config: HYV4FlashVisionConfig) {
        let heads = max(1, config.numAttentionHeads)
        self.numHeads = heads
        self.headDim = max(2, config.hiddenSize / heads)
        self.hiddenSize = config.hiddenSize
        self.scale = Float(1) / Float(self.headDim).squareRoot()
        self._qProj.wrappedValue = Linear(config.hiddenSize, config.hiddenSize, bias: true)
        self._kProj.wrappedValue = Linear(config.hiddenSize, config.hiddenSize, bias: true)
        self._vProj.wrappedValue = Linear(config.hiddenSize, config.hiddenSize, bias: true)
        self._oProj.wrappedValue = Linear(config.hiddenSize, config.hiddenSize, bias: true)
    }

    package func callAsFunction(_ hiddenStates: MLXArray, rotation: (cos: MLXArray, sin: MLXArray)?) -> MLXArray {
        let batch = hiddenStates.dim(0)
        let seqLen = hiddenStates.dim(1)
        let qRaw = qProj(hiddenStates).reshaped(batch, seqLen, numHeads, headDim).transposed(0, 2, 1, 3)
        let kRaw = kProj(hiddenStates).reshaped(batch, seqLen, numHeads, headDim).transposed(0, 2, 1, 3)
        let v = vProj(hiddenStates).reshaped(batch, seqLen, numHeads, headDim).transposed(0, 2, 1, 3)
        let q = rotation.map { HYV4FlashVisionRoPE2D.apply(qRaw, cos: $0.cos, sin: $0.sin) } ?? qRaw
        let k = rotation.map { HYV4FlashVisionRoPE2D.apply(kRaw, cos: $0.cos, sin: $0.sin) } ?? kRaw
        let attended = MLXFast.scaledDotProductAttention(
            queries: q,
            keys: k,
            values: v,
            scale: scale,
            mask: .none
        )
        return oProj(attended.transposed(0, 2, 1, 3).reshaped(batch, seqLen, hiddenSize))
    }
}

package final class HYV4FlashVisionMLP: Module, UnaryLayer {
    @ModuleInfo(key: "dense_h_to_4h") package var denseHTo4H: Linear
    @ModuleInfo(key: "dense_4h_to_h") package var dense4HToH: Linear

    package init(_ config: HYV4FlashVisionConfig) {
        self._denseHTo4H.wrappedValue = Linear(config.hiddenSize, config.intermediateSize, bias: true)
        self._dense4HToH.wrappedValue = Linear(config.intermediateSize, config.hiddenSize, bias: true)
    }

    package func callAsFunction(_ x: MLXArray) -> MLXArray {
        dense4HToH(MLXNN.gelu(denseHTo4H(x)))
    }
}

package final class HYV4FlashVisionBlock: Module {
    @ModuleInfo(key: "input_layernorm") package var inputLayerNorm: LayerNorm
    @ModuleInfo(key: "self_attn") package var selfAttn: HYV4FlashVisionAttention
    @ModuleInfo(key: "post_attention_layernorm") package var postAttentionLayerNorm: LayerNorm
    @ModuleInfo(key: "mlp") package var mlp: HYV4FlashVisionMLP

    package init(_ config: HYV4FlashVisionConfig) {
        self._inputLayerNorm.wrappedValue = LayerNorm(dimensions: config.hiddenSize, eps: config.layerNormEps)
        self._selfAttn.wrappedValue = HYV4FlashVisionAttention(config)
        self._postAttentionLayerNorm.wrappedValue = LayerNorm(dimensions: config.hiddenSize, eps: config.layerNormEps)
        self._mlp.wrappedValue = HYV4FlashVisionMLP(config)
    }

    package func callAsFunction(_ hiddenStates: MLXArray, rotation: (cos: MLXArray, sin: MLXArray)?) -> MLXArray {
        let afterAttn = hiddenStates + selfAttn(inputLayerNorm(hiddenStates), rotation: rotation)
        return afterAttn + mlp(postAttentionLayerNorm(afterAttn))
    }
}

package final class HYV4FlashVisionPerceiver: Module {
    package let spatialMergeSize: Int
    package let textHiddenSize: Int

    @ModuleInfo(key: "norm") package var norm: RMSNorm
    @ModuleInfo(key: "proj_0") package var proj0: Linear
    @ModuleInfo(key: "proj_1") package var proj1: Linear
    @ParameterInfo(key: "image_newline") package var imageNewline: MLXArray

    package init(visionConfig: HYV4FlashVisionConfig, textHiddenSize: Int) {
        let merge = max(1, visionConfig.spatialMergeSize)
        self.spatialMergeSize = merge
        self.textHiddenSize = textHiddenSize
        let mergedDim = visionConfig.hiddenSize * merge * merge
        self._norm.wrappedValue = RMSNorm(dimensions: visionConfig.hiddenSize, eps: visionConfig.layerNormEps)
        self._proj0.wrappedValue = Linear(mergedDim, mergedDim, bias: true)
        self._proj1.wrappedValue = Linear(mergedDim, textHiddenSize, bias: true)
        self._imageNewline.wrappedValue = MLXArray.zeros([textHiddenSize])
    }

    package func callAsFunction(_ hiddenStates: MLXArray, patchRows: Int, patchCols: Int) -> MLXArray {
        let batch = hiddenStates.dim(0)
        let channels = hiddenStates.dim(-1)
        var grid = norm(hiddenStates).reshaped(batch, patchRows, patchCols, channels)
        let merge = spatialMergeSize
        let padH = (merge - (patchRows % merge)) % merge
        let padW = (merge - (patchCols % merge)) % merge
        if padH > 0 || padW > 0 {
            grid = MLX.padded(
                grid,
                widths: [IntOrPair(0), IntOrPair((0, padH)), IntOrPair((0, padW)), IntOrPair(0)]
            )
        }
        let mergedRows = (patchRows + padH) / merge
        let mergedCols = (patchCols + padW) / merge
        let merged = grid
            .reshaped(batch, mergedRows, merge, mergedCols, merge, channels)
            .transposed(0, 1, 3, 2, 4, 5)
            .reshaped(batch, mergedRows, mergedCols, merge * merge * channels)
        let projected = proj1(MLXNN.gelu(proj0(merged)))
        let newline = MLX.broadcast(
            imageNewline.asType(projected.dtype).reshaped(1, 1, 1, textHiddenSize),
            to: [batch, mergedRows, 1, textHiddenSize]
        )
        return MLX.concatenated([projected, newline], axis: 2)
            .reshaped(batch, mergedRows * (mergedCols + 1), textHiddenSize)
    }
}

package final class HYV4FlashVisionTower: Module {
    package let visionConfig: HYV4FlashVisionConfig
    package let textHiddenSize: Int
    private let rope2D: HYV4FlashVisionRoPE2D?

    @ModuleInfo(key: "patch_embedding") package var patchEmbedding: Conv2d
    @ModuleInfo(key: "position_embedding") package var positionEmbedding: Embedding
    @ModuleInfo(key: "blocks") package var blocks: [HYV4FlashVisionBlock]
    @ModuleInfo(key: "perceive") package var perceive: HYV4FlashVisionPerceiver

    package init(visionConfig: HYV4FlashVisionConfig, textHiddenSize: Int) {
        self.visionConfig = visionConfig
        self.textHiddenSize = textHiddenSize
        let headDim = max(2, visionConfig.hiddenSize / max(1, visionConfig.numAttentionHeads))
        self.rope2D = visionConfig.use2DRoPE ? HYV4FlashVisionRoPE2D(headDim: headDim, ropeTheta: visionConfig.ropeTheta) : nil
        let edge = visionConfig.positionEdge
        self._positionEmbedding.wrappedValue = Embedding(embeddingCount: edge * edge + 1, dimensions: visionConfig.hiddenSize)
        self._patchEmbedding.wrappedValue = Conv2d(
            inputChannels: 3,
            outputChannels: visionConfig.hiddenSize,
            kernelSize: IntOrPair(visionConfig.patchSize),
            stride: IntOrPair(visionConfig.patchSize),
            bias: true
        )
        self._blocks.wrappedValue = (0 ..< max(0, visionConfig.numHiddenLayers)).map { _ in
            HYV4FlashVisionBlock(visionConfig)
        }
        self._perceive.wrappedValue = HYV4FlashVisionPerceiver(
            visionConfig: visionConfig,
            textHiddenSize: textHiddenSize
        )
    }

    package func callAsFunction(_ pixelValues: MLXArray, gridTHW: [(Int, Int, Int)]? = nil) -> MLXArray {
        let nhwc = normalizeToNHWC(pixelValues)
        let patchMap = patchEmbedding(nhwc.asType(patchEmbedding.weight.dtype))
        let batch = patchMap.dim(0)
        let (rows, cols) = resolvedGrid(
            patchRows: patchMap.dim(1),
            patchCols: patchMap.dim(2),
            gridTHW: gridTHW
        )
        let rotation = rope2D?.sinCos(rows: rows, cols: cols)
        let positions = patchPositions(rows: rows, cols: cols)
        var hidden = patchMap.reshaped(batch, rows * cols, visionConfig.hiddenSize) + positions.asType(patchMap.dtype)
        for block in blocks {
            hidden = block(hidden, rotation: rotation)
        }
        return perceive(hidden, patchRows: rows, patchCols: cols)
    }

    package func patchPositions(rows: Int, cols: Int) -> MLXArray {
        let edge = visionConfig.positionEdge
        let grid = positionEmbedding.weight[1...].reshaped(edge, edge, visionConfig.hiddenSize).asType(.float32)
        let vertical = interpolate(grid, axis: 0, count: rows)
        return interpolate(vertical, axis: 1, count: cols).reshaped(1, rows * cols, visionConfig.hiddenSize)
    }

    private func interpolate(_ grid: MLXArray, axis: Int, count: Int) -> MLXArray {
        let edge = grid.dim(axis)
        guard count != edge else { return grid }
        let scale = Float(Double(edge) / (Double(count) + 0.1))
        let centers = MLXArray(0 ..< count).asType(.float32) + Float(0.5)
        let sample = MLX.clip(centers * scale - Float(0.5), min: Float(0), max: Float(edge - 1))
        let start = MLX.floor(sample)
        let low = start.asType(.int32)
        let high = MLX.minimum(low + Int32(1), Int32(edge - 1))
        let weight = (sample - start).reshaped(axis == 0 ? [count, 1, 1] : [1, count, 1])
        let first = grid.take(low, axis: axis)
        return first + weight * (grid.take(high, axis: axis) - first)
    }

    package static func sanitizeVisionWeights(
        _ weights: [String: MLXArray],
        expectedPatchShape: [Int]
    ) -> [String: MLXArray] {
        var sanitized: [String: MLXArray] = [:]
        sanitized.reserveCapacity(weights.count)
        for rawKey in weights.keys.sorted() {
            guard let value = weights[rawKey] else { continue }
            let mappedKey = remapVisionKey(rawKey)
            sanitized[mappedKey] = sanitizeVisionTensor(
                key: mappedKey,
                value: value,
                expectedPatchShape: expectedPatchShape
            )
        }
        return sanitized
    }

    private func normalizeToNHWC(_ pixelValues: MLXArray) -> MLXArray {
        var x = pixelValues
        if x.ndim == 3 {
            x = x[.newAxis]
        } else if x.ndim == 5 {
            x = x.reshaped(-1, x.dim(2), x.dim(3), x.dim(4))
        }
        if x.ndim == 4, x.dim(-1) != 3, x.dim(1) == 3 {
            x = x.transposed(0, 2, 3, 1)
        }
        return x
    }

    private func resolvedGrid(
        patchRows: Int,
        patchCols: Int,
        gridTHW: [(Int, Int, Int)]?
    ) -> (rows: Int, cols: Int) {
        if let first = gridTHW?.first,
           first.1 > 0,
           first.2 > 0,
           first.1 * first.2 == patchRows * patchCols {
            return (first.1, first.2)
        }
        return (patchRows, patchCols)
    }

    private static func remapVisionKey(_ rawKey: String) -> String {
        guard rawKey.hasPrefix("vit.") else { return rawKey }
        let remaps: [(String, String)] = [
            ("vit.embeddings.position_embedding.", "vit.position_embedding."),
            ("vit.embeddings.patch_embedding.", "vit.patch_embedding."),
            ("vit.layers.", "vit.blocks."),
            ("vit.perceive.proj.0.", "vit.perceive.proj_0."),
            ("vit.perceive.proj.1.", "vit.perceive.proj_1."),
            ("vit.perceive.proj.2.", "vit.perceive.proj_1."),
        ]
        for (sourcePrefix, targetPrefix) in remaps where rawKey.hasPrefix(sourcePrefix) {
            return targetPrefix + rawKey.dropFirst(sourcePrefix.count)
        }
        return rawKey
    }

    private static func sanitizeVisionTensor(
        key: String,
        value: MLXArray,
        expectedPatchShape: [Int]
    ) -> MLXArray {
        if key == "vit.patch_embedding.weight" {
            return transposePatchEmbeddingIfNeeded(value, expectedPatchShape: expectedPatchShape)
        }
        if key == "vit.perceive.proj_0.weight", value.ndim == 4 {
            return value.transposed(0, 2, 3, 1).reshaped(value.dim(0), -1)
        }
        if key == "vit.perceive.proj_1.weight", value.ndim == 4, value.dim(2) == 1, value.dim(3) == 1 {
            return value.reshaped(value.dim(0), value.dim(1))
        }
        return value
    }

    private static func transposePatchEmbeddingIfNeeded(
        _ tensor: MLXArray,
        expectedPatchShape: [Int]
    ) -> MLXArray {
        guard tensor.ndim == 4, expectedPatchShape.count == 4 else { return tensor }
        if tensor.shape == expectedPatchShape { return tensor }
        let oihwAsOhwi = [tensor.dim(0), tensor.dim(2), tensor.dim(3), tensor.dim(1)]
        if oihwAsOhwi == expectedPatchShape {
            return tensor.transposed(0, 2, 3, 1)
        }
        return tensor
    }
}

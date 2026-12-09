import BasaltCore
import CoreGraphics
import CoreImage
import Foundation
import MLX
import MLXLMCommon
import MLXNN
import MLXVLM

public typealias VisionEncoder = GraniteDoclingVisionEncoder

public struct GraniteDoclingVisionOutput {
    public let finalStates: MLXArray
    public let intermediateStates: [Int: MLXArray]
}

final class GraniteDoclingVisionEmbeddings: Module {
    @ModuleInfo(key: "patch_embedding") var patchEmbedding: Conv2d
    @ModuleInfo(key: "position_embedding") var positionEmbedding: Embedding
    let side: Int

    init(_ config: GraniteDoclingVisionConfiguration) {
        self.side = config.globalPatchesPerSide
        self._patchEmbedding.wrappedValue = Conv2d(
            inputChannels: config.numChannels,
            outputChannels: config.hiddenSize,
            kernelSize: .init(config.patchSize),
            stride: .init(config.patchSize)
        )
        self._positionEmbedding.wrappedValue = Embedding(
            embeddingCount: side * side,
            dimensions: config.hiddenSize
        )
    }

    func callAsFunction(_ pixels: MLXArray) -> MLXArray {
        let embedded = patchEmbedding(pixels)
        let (batch, gridH, gridW) = (embedded.dim(0), embedded.dim(1), embedded.dim(2))
        let flat = embedded.reshaped(batch, gridH * gridW, -1)
        if gridH == side, gridW == side {
            let pos = positionEmbedding(MLXArray(0 ..< (side * side))).reshaped(1, side * side, -1)
            return flat + pos
        }
        let table = positionEmbedding(MLXArray(0 ..< (side * side))).reshaped(side, side, -1)
        let interp = Self.bilinear(table, height: gridH, width: gridW).asType(table.dtype).reshaped(1, gridH * gridW, -1)
        return flat + interp
    }

    private static func bilinear(_ grid: MLXArray, height: Int, width: Int) -> MLXArray {
        func axis(_ size: Int, _ input: Int) -> (low: MLXArray, high: MLXArray, weight: MLXArray) {
            let positions = size == 1
                ? MLXArray([Float(0)])
                : (MLXArray(0 ..< size).asType(.float32) + 0.5) * Float(input) / Float(size) - 0.5
            let low = clip(floor(positions).asType(.int32), min: 0, max: input - 1)
            let high = clip(floor(positions).asType(.int32) + 1, min: 0, max: input - 1)
            return (low, high, positions - low.asType(.float32))
        }
        let (rows, cols) = (axis(height, grid.dim(0)), axis(width, grid.dim(1)))
        let flat = grid.reshaped(-1, grid.dim(-1))
        func gather(_ r: MLXArray, _ c: MLXArray) -> MLXArray {
            flat.take((r.reshaped(-1, 1) * grid.dim(1) + c.reshaped(1, -1)).flattened(), axis: 0).reshaped(height, width, -1)
        }
        let rw = rows.weight.reshaped(height, 1, 1)
        let cw = cols.weight.reshaped(1, width, 1)
        return (1 - rw) * (1 - cw) * gather(rows.low, cols.low)
            + (1 - rw) * cw * gather(rows.low, cols.high)
            + rw * (1 - cw) * gather(rows.high, cols.low)
            + rw * cw * gather(rows.high, cols.high)
    }
}

final class GraniteDoclingVisionAttention: Module {
    @ModuleInfo(key: "q_proj") var qProj: Linear
    @ModuleInfo(key: "k_proj") var kProj: Linear
    @ModuleInfo(key: "v_proj") var vProj: Linear
    @ModuleInfo(key: "out_proj") var outProj: Linear

    let heads: Int
    let headDim: Int
    let scale: Float

    init(_ config: GraniteDoclingVisionConfiguration) {
        self.heads = config.numAttentionHeads
        self.headDim = config.headDim
        self.scale = pow(Float(config.headDim), -0.5)
        self._qProj.wrappedValue = Linear(config.hiddenSize, config.hiddenSize, bias: true)
        self._kProj.wrappedValue = Linear(config.hiddenSize, config.hiddenSize, bias: true)
        self._vProj.wrappedValue = Linear(config.hiddenSize, config.hiddenSize, bias: true)
        self._outProj.wrappedValue = Linear(config.hiddenSize, config.hiddenSize, bias: true)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let (b, l, d) = (x.dim(0), x.dim(1), x.dim(2))
        let q = qProj(x).reshaped(b, l, heads, headDim).transposed(0, 2, 1, 3)
        let k = kProj(x).reshaped(b, l, heads, headDim).transposed(0, 2, 1, 3)
        let v = vProj(x).reshaped(b, l, heads, headDim).transposed(0, 2, 1, 3)
        let attended = MLXFast.scaledDotProductAttention(queries: q, keys: k, values: v, scale: scale, mask: .none)
        return outProj(attended.transposed(0, 2, 1, 3).reshaped(b, l, d))
    }
}

final class GraniteDoclingVisionMLP: Module, UnaryLayer {
    @ModuleInfo var fc1: Linear
    @ModuleInfo var fc2: Linear

    init(_ config: GraniteDoclingVisionConfiguration) {
        self._fc1.wrappedValue = Linear(config.hiddenSize, config.intermediateSize, bias: true)
        self._fc2.wrappedValue = Linear(config.intermediateSize, config.hiddenSize, bias: true)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        fc2(geluApproximate(fc1(x)))
    }
}

final class GraniteDoclingVisionLayer: Module {
    @ModuleInfo(key: "layer_norm1") var layerNorm1: LayerNorm
    @ModuleInfo(key: "self_attn") var selfAttn: GraniteDoclingVisionAttention
    @ModuleInfo(key: "layer_norm2") var layerNorm2: LayerNorm
    @ModuleInfo var mlp: GraniteDoclingVisionMLP

    init(_ config: GraniteDoclingVisionConfiguration) {
        self._layerNorm1.wrappedValue = LayerNorm(dimensions: config.hiddenSize, eps: config.layerNormEps)
        self._selfAttn.wrappedValue = GraniteDoclingVisionAttention(config)
        self._layerNorm2.wrappedValue = LayerNorm(dimensions: config.hiddenSize, eps: config.layerNormEps)
        self._mlp.wrappedValue = GraniteDoclingVisionMLP(config)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let h = x + selfAttn(layerNorm1(x))
        return h + mlp(layerNorm2(h))
    }
}

public final class GraniteDoclingVisionEncoder: Module {
    @ModuleInfo var embeddings: GraniteDoclingVisionEmbeddings
    @ModuleInfo var layers: [GraniteDoclingVisionLayer]
    @ModuleInfo(key: "post_layernorm") var postLayernorm: LayerNorm

    public init(_ config: GraniteDoclingVisionConfiguration) {
        self._embeddings.wrappedValue = GraniteDoclingVisionEmbeddings(config)
        self._layers.wrappedValue = (0 ..< config.numHiddenLayers).map { _ in GraniteDoclingVisionLayer(config) }
        self._postLayernorm.wrappedValue = LayerNorm(dimensions: config.hiddenSize, eps: config.layerNormEps)
    }

    public func callAsFunction(_ pixelValues: MLXArray, tapLayers: Set<Int> = []) -> GraniteDoclingVisionOutput {
        let pixels4D = pixelValues.ndim == 5
            ? pixelValues.reshaped(-1, pixelValues.dim(2), pixelValues.dim(3), pixelValues.dim(4))
            : pixelValues
        let targetDType = embeddings.patchEmbedding.weight.dtype
        var h = embeddings(pixels4D.asType(targetDType)).asType(targetDType)
        var tapped: [Int: MLXArray] = [:]
        for (idx, layer) in layers.enumerated() {
            h = layer(h)
            if tapLayers.contains(idx) {
                tapped[idx] = h
            }
        }
        return GraniteDoclingVisionOutput(finalStates: postLayernorm(h), intermediateStates: tapped)
    }
}

final class GraniteDoclingModalityProjection: Module, UnaryLayer {
    @ModuleInfo var proj: Linear

    init(inputDim: Int, outputDim: Int) {
        self._proj.wrappedValue = Linear(inputDim, outputDim, bias: false)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        proj(x)
    }
}

public final class GraniteDoclingConnector: Module {
    let scaleFactor: Int
    @ModuleInfo(key: "modality_projection") var modalityProjection: GraniteDoclingModalityProjection

    public init(_ config: GraniteDoclingConfiguration) {
        self.scaleFactor = config.scaleFactor
        let inputDim = config.visionConfig.hiddenSize * config.scaleFactor * config.scaleFactor
        self._modalityProjection.wrappedValue = GraniteDoclingModalityProjection(
            inputDim: inputDim,
            outputDim: config.textConfig.hiddenSize
        )
    }

    public static func pixelShuffle(_ x: MLXArray, scaleFactor: Int) -> MLXArray {
        guard scaleFactor > 1 else { return x }
        let (batch, seq, dim) = (x.dim(0), x.dim(1), x.dim(2))
        let side = Int(Double(seq).squareRoot())
        let outSide = side / scaleFactor
        return x.reshaped(batch, outSide, scaleFactor, outSide, scaleFactor, dim)
            .transposed(0, 1, 3, 2, 4, 5)
            .reshaped(batch, outSide * outSide, dim * scaleFactor * scaleFactor)
    }

    public func callAsFunction(_ hiddenStates: MLXArray) -> MLXArray {
        modalityProjection(Self.pixelShuffle(hiddenStates, scaleFactor: scaleFactor))
    }
}

final class GraniteDoclingFusionProjector: Module {
    let visionLayer: Int
    let decoderLayer: Int
    let scaleFactor: Int
    @ModuleInfo var norm: LayerNorm
    @ModuleInfo var proj: Linear

    init(visionLayer: Int, decoderLayer: Int, config: GraniteDoclingConfiguration) {
        self.visionLayer = visionLayer
        self.decoderLayer = decoderLayer
        self.scaleFactor = config.scaleFactor
        let inputDim = config.visionConfig.hiddenSize * config.scaleFactor * config.scaleFactor
        self._norm.wrappedValue = LayerNorm(dimensions: inputDim, eps: config.visionConfig.layerNormEps)
        self._proj.wrappedValue = Linear(inputDim, config.textConfig.hiddenSize, bias: false)
    }

    func callAsFunction(_ intermediateState: MLXArray) -> MLXArray {
        let shuffled = GraniteDoclingConnector.pixelShuffle(intermediateState, scaleFactor: scaleFactor)
        return proj(norm(shuffled)).reshaped(-1, proj.weight.dim(0))
    }
}

public final class GraniteDoclingCrossLayerFusion: Module {
    @ModuleInfo var projectors: [GraniteDoclingFusionProjector]
    public let tapLayers: Set<Int>

    public init(_ config: GraniteDoclingConfiguration) {
        let sortedPairs = config.intermediateFusionLayers.sorted {
            $0.value != $1.value ? $0.value < $1.value : $0.key < $1.key
        }
        self._projectors.wrappedValue = sortedPairs.map { visionLayer, decoderLayer in
            GraniteDoclingFusionProjector(visionLayer: visionLayer, decoderLayer: decoderLayer, config: config)
        }
        self.tapLayers = Set(sortedPairs.map(\.key))
    }

    public func project(intermediateStates: [Int: MLXArray], dtype: DType) -> [Int: MLXArray] {
        var projected: [Int: MLXArray] = [:]
        for projector in projectors {
            guard let state = intermediateStates[projector.visionLayer] else { continue }
            let features = projector(state).asType(dtype)
            if let existing = projected[projector.decoderLayer] {
                projected[projector.decoderLayer] = existing + features
            } else {
                projected[projector.decoderLayer] = features
            }
        }
        return projected
    }

    public static func apply(hidden: MLXArray, visualFeatures: MLXArray, imageMask: MLXArray) -> MLXArray {
        let index = maximum(cumsum(imageMask.asType(.int32), axis: -1) - 1, 0)
        let aligned = visualFeatures.take(index, axis: 0).asType(hidden.dtype)
        return which(imageMask[.ellipsis, .newAxis], hidden + aligned, hidden)
    }
}

public struct GraniteDoclingProcessorConfiguration: Codable, Sendable, Equatable {
    public var imageMean: [Float] = [0.5, 0.5, 0.5]
    public var imageStd: [Float] = [0.5, 0.5, 0.5]
    public var tileSize: Int = 512
    public var imageSize: Int = 512
    public var patchSize: Int = 16
    public var scaleFactor: Int = 2
    public var maxTiles: Int = 16
    public var useGlobalThumbnail: Bool = true
    public var imageToken: String = GraniteDoclingProcessor.imageToken
    public var imageTokenId: Int = 49150

    enum CodingKeys: String, CodingKey {
        case imageMean = "image_mean", imageStd = "image_std", tileSize = "tile_size"
        case imageSize = "image_size", patchSize = "patch_size", scaleFactor = "scale_factor"
        case maxTiles = "max_tiles", useGlobalThumbnail = "use_global_thumbnail"
        case imageToken = "image_token", imageTokenId = "image_token_id"
    }

    public init(_ configure: (inout Self) -> Void = { _ in }) {
        configure(&self)
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        let imgSize = try c.decodeIfPresent(Int.self, forKey: .imageSize) ?? 512
        imageMean = try c.decodeIfPresent([Float].self, forKey: .imageMean) ?? [0.5, 0.5, 0.5]
        imageStd = try c.decodeIfPresent([Float].self, forKey: .imageStd) ?? [0.5, 0.5, 0.5]
        imageSize = imgSize
        tileSize = try c.decodeIfPresent(Int.self, forKey: .tileSize) ?? imgSize
        patchSize = try c.decodeIfPresent(Int.self, forKey: .patchSize) ?? 16
        scaleFactor = try c.decodeIfPresent(Int.self, forKey: .scaleFactor) ?? 2
        maxTiles = try c.decodeIfPresent(Int.self, forKey: .maxTiles) ?? 16
        useGlobalThumbnail = try c.decodeIfPresent(Bool.self, forKey: .useGlobalThumbnail) ?? true
        imageToken = try c.decodeIfPresent(String.self, forKey: .imageToken) ?? GraniteDoclingProcessor.imageToken
        imageTokenId = try c.decodeIfPresent(Int.self, forKey: .imageTokenId) ?? 49150
    }
}

public enum GraniteDoclingImageTiler {
    public static func tileGrid(width: Int, height: Int, tileSize: Int, maxTiles: Int) -> (columns: Int, rows: Int) {
        guard width > 0, height > 0, tileSize > 0, maxTiles > 0 else { return (1, 1) }
        var cols = max(1, Int((Double(width) / Double(tileSize)).rounded(.up)))
        var rows = max(1, Int((Double(height) / Double(tileSize)).rounded(.up)))
        while cols * rows > maxTiles {
            if cols >= rows, cols > 1 { cols -= 1 }
            else if rows > 1 { rows -= 1 }
            else { break }
        }
        return (cols, rows)
    }

    public static func prepareTiles(
        _ image: CIImage,
        config: GraniteDoclingProcessorConfiguration
    ) throws(BasaltError) -> (pixels: MLXArray, frames: [THW]) {
        guard !image.extent.isInfinite, image.extent.width.isFinite, image.extent.height.isFinite,
              image.extent.width * image.extent.height <= CGFloat(ImageInput.maxPixels) else {
            throw .invalidRequestStructure(details: "granite_docling cannot read an unbounded or oversized image")
        }
        let extent = image.extent.integral
        let (width, height) = (Int(extent.width), Int(extent.height))
        guard width > 0, height > 0 else {
            throw .invalidRequestStructure(details: "granite_docling cannot read an empty image \(width)x\(height)")
        }
        let (cols, rows) = tileGrid(width: width, height: height, tileSize: config.tileSize, maxTiles: config.maxTiles)
        let tileSide = config.tileSize
        let canvas = try ImageCanvas.rgb(image, width: cols * tileSide, height: rows * tileSide)
        var views = [canvas.reshaped(rows, tileSide, cols, tileSide, 3).transposed(0, 2, 1, 3, 4).reshaped(rows * cols, tileSide, tileSide, 3)]
        if config.useGlobalThumbnail {
            let global = try ImageCanvas.rgb(image, width: tileSide, height: tileSide).expandedDimensions(axis: 0)
            views.append(global)
        }
        let stacked = concatenated(views, axis: 0).asType(.float32) / 255.0
        let normalized = (stacked - MLXArray(config.imageMean)) / MLXArray(config.imageStd)
        let patchGrid = tileSide / max(1, config.patchSize)
        let frames = (0 ..< normalized.dim(0)).map { _ in THW(1, patchGrid, patchGrid) }
        return (normalized, frames)
    }
}

public struct GraniteDoclingProcessor: UserInputProcessor {
    public static let processorType = "GraniteDoclingProcessor"
    public static let imageToken = "<image>"

    public let config: GraniteDoclingProcessorConfiguration
    public let tokenizer: any Tokenizer

    public init(_ config: GraniteDoclingProcessorConfiguration, tokenizer: any Tokenizer) {
        (self.config, self.tokenizer) = (config, tokenizer)
    }

    public static func messages(_ input: UserInput) -> [Message] {
        func message(_ role: String, _ text: String, images: Int) -> Message {
            ["role": role, "content": Array(repeating: ["type": "image"], count: images) + [["type": "text", "text": text]]]
        }
        return switch input.prompt {
        case .text(let text): [message("user", text, images: input.images.count)]
        case .messages(let messages): messages
        case .chat(let messages): messages.map { message($0.role.rawValue, $0.content, images: $0.images.count) }
        }
    }

    public static func expanded(
        _ tokens: [Int],
        token: Int,
        imageFrameCounts: [Int],
        tokensPerFrame: Int
    ) throws(BasaltError) -> [Int] {
        guard tokens.count(where: { $0 == token }) == imageFrameCounts.count else {
            throw .invalidRequestStructure(details: "granite_docling prompt image placeholder count does not match provided images")
        }
        var pending = imageFrameCounts[...]
        return tokens.flatMap { id -> [Int] in
            guard id == token, let count = pending.popFirst() else { return [id] }
            return Array(repeating: token, count: count * tokensPerFrame)
        }
    }

    public func prepare(input: UserInput) async throws -> LMInput {
        let placeholderId = tokenizer.convertTokenToId(config.imageToken) ?? config.imageTokenId
        let tokens = try tokenizedPrompt(input, placeholderId: placeholderId)
        guard !input.images.isEmpty else {
            return LMInput(tokens: MLXArray(tokens.map { Int32($0) }))
        }
        let prepared = try input.images.map {
            try GraniteDoclingImageTiler.prepareTiles(
                MediaProcessing.apply(try $0.asCIImage(), processing: input.processing),
                config: config
            )
        }
        let patchGrid = config.tileSize / max(1, config.patchSize)
        let tokensPerFrame = (patchGrid / config.scaleFactor) * (patchGrid / config.scaleFactor)
        let expandedTokens = try Self.expanded(
            tokens, token: placeholderId,
            imageFrameCounts: prepared.map { $0.pixels.dim(0) }, tokensPerFrame: tokensPerFrame
        )
        let ids = MLXArray(expandedTokens.map { Int32($0) })[.newAxis]
        return LMInput(
            text: LMInput.Text(tokens: ids, mask: ones(like: ids).asType(.int8)),
            image: LMInput.ProcessedImage(
                pixels: concatenated(prepared.map(\.pixels), axis: 0),
                frames: prepared.flatMap(\.frames)
            )
        )
    }

    private func tokenizedPrompt(_ input: UserInput, placeholderId: Int) throws -> [Int] {
        if let applied = try? tokenizer.applyChatTemplate(
            messages: Self.messages(input), tools: input.tools, additionalContext: input.additionalContext
        ), input.images.isEmpty || applied.count(where: { $0 == placeholderId }) == input.images.count {
            return applied
        }
        let text = Self.extractText(input)
        if !input.images.isEmpty, tokenizer.convertTokenToId(config.imageToken) != nil {
            let prompt = String(repeating: config.imageToken + "\n", count: input.images.count) + text
            if let applied = try? tokenizer.applyChatTemplate(
                messages: [["role": "user", "content": prompt]],
                tools: input.tools,
                additionalContext: input.additionalContext
            ), applied.count(where: { $0 == placeholderId }) == input.images.count {
                return applied
            }
        }
        return Array(repeating: placeholderId, count: input.images.count)
            + tokenizer.encode(text: text, addSpecialTokens: false)
    }

    private static func extractText(_ input: UserInput) -> String {
        switch input.prompt {
        case .text(let text):
            return text
        case .chat(let msgs):
            return msgs.map(\.content).joined(separator: "\n")
        case .messages(let msgs):
            return msgs.compactMap { message -> String? in
                if let text = message["content"] as? String { return text }
                guard let parts = message["content"] as? [[String: any Sendable]] else { return nil }
                return parts.compactMap { $0["text"] as? String }.joined(separator: "\n")
            }.joined(separator: "\n")
        }
    }
}

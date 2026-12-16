import Foundation
import MLX

public struct UzuVisionPatchifyConfig: Sendable {
    public let patchSize: Int
    public let mergeSize: Int
    public let temporalPatchSize: Int
    public let pixelScale: Float?
    public let outputDType: DType
    public let useMetal: Bool

    public init(
        patchSize: Int,
        mergeSize: Int = 1,
        temporalPatchSize: Int = 1,
        pixelScale: Float? = nil,
        outputDType: DType = .bfloat16,
        useMetal: Bool = true
    ) {
        self.patchSize = patchSize
        self.mergeSize = mergeSize
        self.temporalPatchSize = temporalPatchSize
        self.pixelScale = pixelScale
        self.outputDType = outputDType
        self.useMetal = useMetal
    }
}

public struct UzuVisionPosEmbedConfig: Sendable {
    public let side: Int
    public let gridWidth: Int
    public let gridHeight: Int
    public let mergeSize: Int
    public let useMetal: Bool

    public init(
        side: Int,
        gridWidth: Int,
        gridHeight: Int,
        mergeSize: Int = 1,
        useMetal: Bool = true
    ) {
        self.side = side
        self.gridWidth = gridWidth
        self.gridHeight = gridHeight
        self.mergeSize = mergeSize
        self.useMetal = useMetal
    }
}

public enum UzuVisionMetalKernels {
    public static let supportedFloatDTypes: Set<DType> = [.float32, .float16, .bfloat16]

    private static let patchifyKernel = MLXFast.metalKernel(
        name: "uzu_vision_patchify",
        inputNames: ["pixels", "image_mean", "image_std", "params", "dims"],
        outputNames: ["patches"],
        source: UzuVisionMetalMSL.patchifySource,
        header: UzuVisionMetalMSL.header,
        ensureRowContiguous: true
    )

    private static let positionEmbeddingKernel = MLXFast.metalKernel(
        name: "uzu_vision_position_embedding",
        inputNames: ["table", "stream", "dims"],
        outputNames: ["output"],
        source: UzuVisionMetalMSL.positionEmbeddingSource,
        header: UzuVisionMetalMSL.header,
        ensureRowContiguous: true
    )

    private static let headPaddingKernel = MLXFast.metalKernel(
        name: "uzu_vision_head_padding",
        inputNames: ["input", "dims"],
        outputNames: ["output"],
        source: UzuVisionMetalMSL.headPaddingSource,
        header: UzuVisionMetalMSL.header,
        ensureRowContiguous: true
    )

    public static func patchify(
        pixels: MLXArray,
        imageMean: MLXArray,
        imageStd: MLXArray,
        config: UzuVisionPatchifyConfig
    ) -> MLXArray {
        guard config.useMetal,
              Device.defaultDevice() == .gpu,
              pixels.ndim == 3, pixels.size > 0,
              pixels.dtype == .uint8 || supportedFloatDTypes.contains(pixels.dtype),
              supportedFloatDTypes.contains(config.outputDType),
              supportedFloatDTypes.contains(imageMean.dtype),
              supportedFloatDTypes.contains(imageStd.dtype),
              config.patchSize > 0, config.mergeSize > 0, config.temporalPatchSize > 0
        else {
            return referencePatchify(pixels: pixels, imageMean: imageMean, imageStd: imageStd, config: config)
        }
        let height = pixels.dim(0), width = pixels.dim(1), channels = pixels.dim(2)
        let blockSpan = config.patchSize * config.mergeSize
        guard height > 0, width > 0, channels > 0,
              height.isMultiple(of: blockSpan), width.isMultiple(of: blockSpan),
              imageMean.ndim == 1, imageMean.dim(0) == channels,
              imageStd.ndim == 1, imageStd.dim(0) == channels
        else {
            return referencePatchify(pixels: pixels, imageMean: imageMean, imageStd: imageStd, config: config)
        }
        let rows = (height / config.patchSize) * (width / config.patchSize)
        let patchDim = channels * config.temporalPatchSize * config.patchSize * config.patchSize
        let total = rows * patchDim
        guard total <= Int(Int32.max) else {
            return referencePatchify(pixels: pixels, imageMean: imageMean, imageStd: imageStd, config: config)
        }
        let scale = config.pixelScale ?? (pixels.dtype == .uint8 ? Float(1.0 / 255.0) : 1.0)
        let params = MLXArray([scale, 0, 0, 0, 0, 0, 0, 0])
        let dims = MLXArray([
            Int32(width), Int32(channels), Int32(config.patchSize),
            Int32(config.mergeSize), Int32(config.temporalPatchSize), Int32(rows), Int32(patchDim), 0,
        ])
        let tgX = min(256, max(1, total))
        let gridX = ((total + tgX - 1) / tgX) * tgX
        return patchifyKernel(
            [pixels, imageMean, imageStd, params, dims],
            template: [("TOUT", config.outputDType)],
            grid: (gridX, 1, 1),
            threadGroup: (tgX, 1, 1),
            outputShapes: [[rows, patchDim]],
            outputDTypes: [config.outputDType]
        )[0]
    }

    public static func addPositionEmbedding(
        stream: MLXArray,
        table: MLXArray,
        config: UzuVisionPosEmbedConfig
    ) -> MLXArray {
        guard config.useMetal,
              Device.defaultDevice() == .gpu,
              stream.ndim == 2 || stream.ndim == 3,
              stream.size > 0,
              table.ndim == 2,
              supportedFloatDTypes.contains(stream.dtype),
              supportedFloatDTypes.contains(table.dtype),
              config.side >= 1, config.gridWidth >= 1, config.gridHeight >= 1, config.mergeSize >= 1,
              config.gridWidth.isMultiple(of: config.mergeSize),
              config.gridHeight.isMultiple(of: config.mergeSize)
        else {
            return referenceAddPositionEmbedding(stream: stream, table: table, config: config)
        }
        let rowsPerBatch = config.gridWidth * config.gridHeight
        let modelDim = stream.dim(-1)
        let streamRows = stream.ndim == 2 ? stream.dim(0) : stream.dim(1)
        let totalRows = stream.size / modelDim
        guard modelDim > 0, streamRows == rowsPerBatch,
              table.dim(0) == config.side * config.side, table.dim(1) == modelDim,
              stream.size <= Int(Int32.max)
        else {
            return referenceAddPositionEmbedding(stream: stream, table: table, config: config)
        }
        let total = totalRows * modelDim
        let tgX = min(256, max(1, total))
        let gridX = ((total + tgX - 1) / tgX) * tgX
        let dims = MLXArray([
            Int32(config.side), Int32(config.gridWidth), Int32(config.gridHeight),
            Int32(config.mergeSize), Int32(modelDim), Int32(totalRows), 0, 0,
        ])
        let out = positionEmbeddingKernel(
            [table, stream.reshaped(totalRows, modelDim), dims],
            template: [("T", stream.dtype)],
            grid: (gridX, 1, 1),
            threadGroup: (tgX, 1, 1),
            outputShapes: [[totalRows, modelDim]],
            outputDTypes: [stream.dtype]
        )[0]
        return out.reshaped(stream.shape)
    }

    public static func padHeads(
        _ input: MLXArray,
        inputHeadDim: Int,
        outputHeadDim: Int,
        useMetal: Bool = true
    ) -> MLXArray {
        guard useMetal,
              Device.defaultDevice() == .gpu,
              input.ndim >= 1, input.size > 0,
              inputHeadDim > 0, outputHeadDim > 0,
              supportedFloatDTypes.contains(input.dtype),
              input.dim(-1).isMultiple(of: inputHeadDim)
        else {
            return referencePadHeads(input, inputHeadDim: inputHeadDim, outputHeadDim: outputHeadDim)
        }
        let totalHeads = input.size / inputHeadDim
        let total = totalHeads * outputHeadDim
        guard total <= Int(Int32.max) else {
            return referencePadHeads(input, inputHeadDim: inputHeadDim, outputHeadDim: outputHeadDim)
        }
        let outShape: [Int]
        if input.dim(-1) == inputHeadDim {
            outShape = Array(input.shape.dropLast()) + [outputHeadDim]
        } else {
            let headCount = input.dim(-1) / inputHeadDim
            outShape = Array(input.shape.dropLast()) + [headCount * outputHeadDim]
        }
        let tgX = min(256, max(1, total))
        let gridX = ((total + tgX - 1) / tgX) * tgX
        let dims = MLXArray([Int32(inputHeadDim), Int32(outputHeadDim), Int32(totalHeads), 0, 0, 0, 0, 0])
        let out = headPaddingKernel(
            [input.reshaped(totalHeads, inputHeadDim), dims],
            template: [("T", input.dtype)],
            grid: (gridX, 1, 1),
            threadGroup: (tgX, 1, 1),
            outputShapes: [[totalHeads, outputHeadDim]],
            outputDTypes: [input.dtype]
        )[0]
        return out.reshaped(outShape)
    }
}

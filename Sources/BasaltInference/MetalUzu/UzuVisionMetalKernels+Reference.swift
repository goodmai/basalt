import Foundation
import MLX

extension UzuVisionMetalKernels {
    static func patchCoordinates(row: Int, gridWidth: Int, mergeSize: Int) -> (x: Int, y: Int) {
        let blockSize = mergeSize * mergeSize
        let blocksPerRow = gridWidth / mergeSize
        let block = row / blockSize
        let inBlock = row % blockSize
        let y = (block / blocksPerRow) * mergeSize + inBlock / mergeSize
        let x = (block % blocksPerRow) * mergeSize + inBlock % mergeSize
        return (x, y)
    }

    static func linspaceCoord(index: Int, count: Int, side: Int) -> Float {
        if count <= 1 { return 0 }
        let end = Float(side - 1)
        let step = end / Float(count - 1)
        return index < count / 2 ? Float(index) * step : end - Float(count - index - 1) * step
    }

    public static func referencePatchify(
        pixels: MLXArray,
        imageMean: MLXArray,
        imageStd: MLXArray,
        config: UzuVisionPatchifyConfig
    ) -> MLXArray {
        let height = pixels.dim(0), width = pixels.dim(1), channels = pixels.dim(2)
        let ps = config.patchSize, ms = config.mergeSize, tps = config.temporalPatchSize
        let gridWidth = width / ps, gridHeight = height / ps
        let rows = gridWidth * gridHeight
        let patchArea = ps * ps
        let patchDim = channels * tps * patchArea
        let scale = config.pixelScale ?? (pixels.dtype == .uint8 ? Float(1.0 / 255.0) : 1.0)
        let pixArr = pixels.asType(.float32).asArray(Float.self)
        let meanArr = imageMean.asType(.float32).asArray(Float.self)
        let stdArr = imageStd.asType(.float32).asArray(Float.self)
        var out = [Float](repeating: 0, count: rows * patchDim)
        for row in 0 ..< rows {
            let pos = patchCoordinates(row: row, gridWidth: gridWidth, mergeSize: ms)
            for col in 0 ..< patchDim {
                let c = col / (tps * patchArea)
                let rem = col % patchArea
                let y = pos.y * ps + rem / ps
                let x = pos.x * ps + rem % ps
                let raw = pixArr[(y * width + x) * channels + c] * scale
                out[row * patchDim + col] = (raw - meanArr[c]) / stdArr[c]
            }
        }
        return MLXArray(out, [rows, patchDim]).asType(config.outputDType)
    }

    public static func referenceAddPositionEmbedding(
        stream: MLXArray,
        table: MLXArray,
        config: UzuVisionPosEmbedConfig
    ) -> MLXArray {
        let rowsPerBatch = config.gridWidth * config.gridHeight
        let modelDim = stream.dim(-1)
        let totalRows = stream.size / modelDim
        let streamArr = stream.asType(.float32).asArray(Float.self)
        let tableArr = table.asType(.float32).asArray(Float.self)
        var out = [Float](repeating: 0, count: totalRows * modelDim)
        for gRow in 0 ..< totalRows {
            let row = gRow % rowsPerBatch
            let pos = patchCoordinates(row: row, gridWidth: config.gridWidth, mergeSize: config.mergeSize)
            let y = linspaceCoord(index: pos.y, count: config.gridHeight, side: config.side)
            let x = linspaceCoord(index: pos.x, count: config.gridWidth, side: config.side)
            let y0 = Int(y), x0 = Int(x)
            let y1 = min(y0 + 1, config.side - 1), x1 = min(x0 + 1, config.side - 1)
            let dy = y - Float(y0), dx = x - Float(x0)
            let corners = [
                (y0 * config.side + x0, (1 - dy) * (1 - dx)),
                (y0 * config.side + x1, (1 - dy) * dx),
                (y1 * config.side + x0, dy * (1 - dx)),
                (y1 * config.side + x1, dy * dx),
            ]
            for c in 0 ..< modelDim {
                var emb: Float = 0
                for (tRow, w) in corners {
                    emb += tableArr[tRow * modelDim + c] * w
                }
                out[gRow * modelDim + c] = streamArr[gRow * modelDim + c] + emb
            }
        }
        return MLXArray(out, [totalRows, modelDim]).asType(stream.dtype).reshaped(stream.shape)
    }

    public static func referencePadHeads(
        _ input: MLXArray,
        inputHeadDim: Int,
        outputHeadDim: Int
    ) -> MLXArray {
        let totalHeads = input.size / inputHeadDim
        let x2D = input.reshaped(totalHeads, inputHeadDim)
        let out2D: MLXArray
        if outputHeadDim <= inputHeadDim {
            out2D = x2D[0..., 0 ..< outputHeadDim]
        } else {
            let pad = MLXArray.zeros([totalHeads, outputHeadDim - inputHeadDim], dtype: input.dtype)
            out2D = concatenated([x2D, pad], axis: 1)
        }
        let outShape: [Int]
        if input.dim(-1) == inputHeadDim {
            outShape = Array(input.shape.dropLast()) + [outputHeadDim]
        } else {
            let headCount = input.dim(-1) / inputHeadDim
            outShape = Array(input.shape.dropLast()) + [headCount * outputHeadDim]
        }
        return out2D.reshaped(outShape)
    }
}

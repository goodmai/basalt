import Foundation
import MLX
import BasaltCore

enum VisionImageResampler {
    static func antialiasedBilinear(from input: Int, to output: Int) -> [[Double]] {
        let stretch = output < input ? Double(input) / Double(output) : 1.0
        return (0 ..< output).map { o in
            let center = (Double(o) + 0.5) / Double(output) * Double(input) - 0.5
            let weights = (0 ..< input).map { i in
                max(0.0, 1.0 - abs(Double(i) - center) / stretch)
            }
            let total = weights.reduce(0, +)
            return total > 1e-8 ? weights.map { $0 / total } : weights
        }
    }

    static func weights(mode: VisionResampleMode, from input: Int, to output: Int) -> MLXArray {
        let rows: [[Double]] = switch mode {
        case .bilinear: antialiasedBilinear(from: input, to: output)
        case .bicubic: DeepSeekOCRResample.antialiased(from: input, to: output)
        }
        return DeepSeekOCRResample.matrix(rows)
    }

    static func resizeHWC(_ grid: MLXArray, height outH: Int, width outW: Int, mode: VisionResampleMode) -> MLXArray {
        let inH = grid.dim(0)
        let inW = grid.dim(1)
        let channels = grid.dim(2)
        guard inH != outH || inW != outW else { return grid }
        let dtype = grid.dtype
        let floatGrid = grid.asType(.float32)
        let vertical: MLXArray
        if inH != outH {
            let wH = weights(mode: mode, from: inH, to: outH)
            vertical = matmul(wH, floatGrid.reshaped(inH, inW * channels)).reshaped(outH, inW, channels)
        } else {
            vertical = floatGrid
        }
        let horizontal: MLXArray
        if inW != outW {
            let wW = weights(mode: mode, from: inW, to: outW)
            horizontal = matmul(vertical.transposed(0, 2, 1), wW.transposed(1, 0)).transposed(0, 2, 1)
        } else {
            horizontal = vertical
        }
        return horizontal.asType(dtype)
    }
}

struct PreparedVisionImage {
    let pixelValuesHWC: MLXArray
    let gridHeight: Int
    let gridWidth: Int
}

enum VisionImagePreprocessor {
    static func preprocess(_ image: ImageInput, config: VisionPreprocessorConfig) throws(BasaltError) -> PreparedVisionImage {
        let decoded = try ImagePNGCodec.decodePixels(image.data)
        return preprocessDecoded(decoded, config: config)
    }

    static func preprocessDecoded(_ decoded: DecodedImageBuffer, config: VisionPreprocessorConfig) -> PreparedVisionImage {
        let (targetH, targetW) = config.targetImageSize(originalWidth: decoded.width, originalHeight: decoded.height)
        let rgba = MLXArray(decoded.pixels, [decoded.height, decoded.width, decoded.channels])
        let rgb = rgba[0..., 0..., 0 ..< 3].asType(.float32)
        var resized = VisionImageResampler.resizeHWC(rgb, height: targetH, width: targetW, mode: config.resample)
        if targetH != decoded.height || targetW != decoded.width {
            resized = clip(resized, min: Float(0.0), max: Float(1.0))
        }
        if config.scaleBeforeNormalize != 1.0 {
            resized = resized * config.scaleBeforeNormalize
        }
        let mean = MLXArray(config.mean, [1, 1, 3])
        let std = MLXArray(config.std, [1, 1, 3])
        let normalized = (resized - mean) / std
        let patchSize = max(1, config.patchSize)
        return PreparedVisionImage(
            pixelValuesHWC: normalized,
            gridHeight: max(1, targetH / patchSize),
            gridWidth: max(1, targetW / patchSize))
    }

    static func pixelValuesNHWC(_ images: [PreparedVisionImage], dtype: DType = .float32) -> MLXArray {
        stacked(images.map(\.pixelValuesHWC), axis: 0).asType(dtype)
    }

    static func patchify(pixelValuesHWC: MLXArray, patchSize: Int, gridHeight: Int, gridWidth: Int) -> MLXArray {
        let channels = pixelValuesHWC.dim(2)
        return pixelValuesHWC
            .reshaped(gridHeight, patchSize, gridWidth, patchSize, channels)
            .transposed(0, 2, 1, 3, 4)
            .reshaped(gridHeight * gridWidth, patchSize * patchSize * channels)
    }
}

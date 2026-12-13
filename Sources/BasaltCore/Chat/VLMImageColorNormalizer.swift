import CoreGraphics
import Foundation
import ImageIO

public enum VLMImageColorModel: String, Sendable, Equatable {
    case rgb
    case monochrome
    case cmyk
    case indexed
    case other
}

public struct NormalizedRGBImage: Sendable, Equatable {
    public let width: Int
    public let height: Int
    public let sourceColorModel: VLMImageColorModel
    public let wasConvertedToRGB: Bool
    public let rgbBytes: [UInt8]

    public var channelCount: Int { 3 }
}

public enum VLMImageColorNormalizer {
    public static let maxDimension = 16_384

    public static func normalizeToRGB(_ data: Data) throws(BasaltError) -> NormalizedRGBImage {
        try ImageInput.checkPixels(data)
        guard !data.isEmpty,
              let source = CGImageSourceCreateWithData(data as CFData, nil),
              let cgImage = CGImageSourceCreateImageAtIndex(source, 0, nil) else {
            throw .invalidRequestStructure(details: "VLM image payload is not a valid decodable image")
        }
        return try normalizeToRGB(cgImage)
    }

    public static func normalizeToRGB(_ image: CGImage) throws(BasaltError) -> NormalizedRGBImage {
        let width = image.width
        let height = image.height
        guard width > 0, height > 0, width <= maxDimension, height <= maxDimension else {
            throw .invalidRequestStructure(details: "VLM image dimensions \(width)x\(height) exceed \(maxDimension)px limit")
        }
        let product = width.multipliedReportingOverflow(by: height)
        guard !product.overflow, product.partialValue <= ImageInput.maxPixels else {
            throw .invalidRequestStructure(details: "VLM image pixel count exceeds limit")
        }
        let model = colorModel(of: image.colorSpace)
        let alphaInfo = image.alphaInfo
        let hasAlpha = alphaInfo != .none && alphaInfo != .noneSkipFirst && alphaInfo != .noneSkipLast
        let wasConverted = model != .rgb || hasAlpha || image.bitsPerComponent != 8
        let srgb = CGColorSpace(name: CGColorSpace.sRGB) ?? CGColorSpaceCreateDeviceRGB()
        let bitmapInfo = CGImageAlphaInfo.noneSkipLast.rawValue | CGBitmapInfo.byteOrder32Big.rawValue
        guard let ctx = CGContext(
            data: nil,
            width: width,
            height: height,
            bitsPerComponent: 8,
            bytesPerRow: width * 4,
            space: srgb,
            bitmapInfo: bitmapInfo
        ) else {
            throw .invalidRequestStructure(details: "VLM image failed to allocate sRGB normalization context")
        }
        let rect = CGRect(x: 0, y: 0, width: width, height: height)
        ctx.setFillColor(red: 1, green: 1, blue: 1, alpha: 1)
        ctx.fill(rect)
        ctx.draw(image, in: rect)
        guard let rendered = ctx.makeImage(),
              let raw = rendered.dataProvider?.data as Data? else {
            throw .invalidRequestStructure(details: "VLM image failed sRGB rasterization")
        }
        let bytesPerRow = rendered.bytesPerRow
        var rgb = [UInt8](repeating: 0, count: width * height * 3)
        for y in 0 ..< height {
            let row = y * bytesPerRow
            for x in 0 ..< width {
                let src = row + x * 4
                let dst = (y * width + x) * 3
                guard src + 2 < raw.count else { continue }
                rgb[dst] = raw[src]
                rgb[dst + 1] = raw[src + 1]
                rgb[dst + 2] = raw[src + 2]
            }
        }
        return NormalizedRGBImage(
            width: width,
            height: height,
            sourceColorModel: model,
            wasConvertedToRGB: wasConverted,
            rgbBytes: rgb
        )
    }

    private static func colorModel(of space: CGColorSpace?) -> VLMImageColorModel {
        guard let space else { return .other }
        switch space.model {
        case .rgb: return .rgb
        case .monochrome: return .monochrome
        case .cmyk: return .cmyk
        case .indexed: return .indexed
        default: return .other
        }
    }
}

import BasaltCore
import Foundation
import MLX

public struct NormalizedSurfaceRect: Sendable, Equatable, Codable {
    public static let fullFrame = NormalizedSurfaceRect(x: 0, y: 0, w: 1, h: 1)

    public var x: Float
    public var y: Float
    public var w: Float
    public var h: Float

    public init(x: Float, y: Float, w: Float, h: Float) {
        self.x = x
        self.y = y
        self.w = w
        self.h = h
    }

    public func validated() throws(BasaltError) {
        guard x.isFinite, y.isFinite, w.isFinite, h.isFinite else {
            throw .invalidRequestStructure(details: "surface warp: targetRect coordinates must be finite")
        }
        guard w > 0, h > 0 else {
            throw .invalidRequestStructure(details: "surface warp: targetRect width and height must be positive")
        }
        guard x >= 0, y >= 0, x + w <= 1, y + h <= 1 else {
            throw .invalidRequestStructure(details: "surface warp: targetRect must lie inside normalized [0, 1] bounds")
        }
    }
}

public struct SurfaceWarpSpec: Sendable, Equatable, Codable {
    public var targetRect: NormalizedSurfaceRect
    public var parabolaCurvature: Float
    public var opacity: Float
    public var featherPixels: Int

    public init(
        targetRect: NormalizedSurfaceRect,
        parabolaCurvature: Float = 0,
        opacity: Float = 1,
        featherPixels: Int = 0
    ) {
        self.targetRect = targetRect
        self.parabolaCurvature = parabolaCurvature
        self.opacity = opacity
        self.featherPixels = featherPixels
    }

    public func validated() throws(BasaltError) {
        try targetRect.validated()
        guard parabolaCurvature.isFinite else {
            throw .invalidRequestStructure(details: "surface warp: parabolaCurvature must be finite")
        }
        guard opacity.isFinite, opacity >= 0, opacity <= 1 else {
            throw .invalidRequestStructure(details: "surface warp: opacity must be finite and within [0, 1]")
        }
        guard featherPixels >= 0 else {
            throw .invalidRequestStructure(details: "surface warp: featherPixels must be non-negative")
        }
    }
}

private struct WarpedCoordinateGrid {
    let uSrc: MLXArray
    let vSrc: MLXArray
    let inBounds: MLXArray
    let baseHeight: Int
    let baseWidth: Int
}

public enum SurfaceOverlayWarpMetal {
    private static let maxAxisPixels = 32_768

    public static func applyMultiplyWarp(
        base: MLXArray,
        overlay: MLXArray,
        alpha: MLXArray? = nil,
        spec: SurfaceWarpSpec
    ) throws(BasaltError) -> (composited: MLXArray, inpaintMask: MLXArray) {
        try spec.validated()
        let baseF = try validateRGBTensor(base, name: "base")
        let overlayF = try validateRGBTensor(overlay, name: "overlay")
        let alphaF: MLXArray?
        if let alpha {
            alphaF = try validateAlphaTensor(alpha, height: overlayF.dim(0), width: overlayF.dim(1))
        } else {
            alphaF = nil
        }

        let height = baseF.dim(0)
        let width = baseF.dim(1)
        let grid = warpedSourceCoordinates(height: height, width: width, spec: spec)
        let featherMask = computeFeatherMask(grid: grid, spec: spec)

        let warpedOverlay: MLXArray
        let sampledAlpha: MLXArray
        if let alphaF {
            let combined = MLX.concatenated([overlayF, alphaF], axis: -1)
            let sampled = bilinearSample(source: combined, uSrc: grid.uSrc, vSrc: grid.vSrc)
            warpedOverlay = sampled[0..., 0..., 0 ..< 3]
            sampledAlpha = sampled[0..., 0..., 3 ..< 4]
        } else {
            warpedOverlay = bilinearSample(source: overlayF, uSrc: grid.uSrc, vSrc: grid.vSrc)
            sampledAlpha = MLXArray.ones([height, width, 1], dtype: .float32)
        }

        let inpaintMask = MLX.clip(featherMask * sampledAlpha * spec.opacity, min: Float(0), max: Float(1))
        let composited = baseF * (Float(1) - inpaintMask) + (baseF * warpedOverlay) * inpaintMask
        MLX.eval(composited, inpaintMask)
        return (composited: composited, inpaintMask: inpaintMask)
    }

    private static func validateRGBTensor(_ tensor: MLXArray, name: String) throws(BasaltError) -> MLXArray {
        guard tensor.ndim == 3, tensor.dim(0) >= 1, tensor.dim(1) >= 1, tensor.dim(2) == 3 else {
            throw .invalidRequestStructure(details: "surface warp: \(name) must have shape [H, W, 3] with H, W >= 1")
        }
        guard tensor.dim(0) <= maxAxisPixels, tensor.dim(1) <= maxAxisPixels else {
            throw .invalidRequestStructure(details: "surface warp: \(name) spatial extent exceeds \(maxAxisPixels) px")
        }
        guard tensor.dtype.isFloatingPoint else {
            throw .invalidRequestStructure(details: "surface warp: \(name) must have a floating-point dtype")
        }
        let f32 = tensor.asType(.float32)
        let valid = (MLX.isFinite(f32) .&& (f32 .>= Float(0)) .&& (f32 .<= Float(1))).all().item(Bool.self)
        guard valid else {
            throw .invalidRequestStructure(details: "surface warp: \(name) values must be finite and in [0, 1]")
        }
        return f32
    }

    private static func validateAlphaTensor(
        _ alpha: MLXArray,
        height: Int,
        width: Int
    ) throws(BasaltError) -> MLXArray {
        guard alpha.dtype.isFloatingPoint else {
            throw .invalidRequestStructure(details: "surface warp: alpha must have a floating-point dtype")
        }
        let reshaped: MLXArray
        if alpha.ndim == 2, alpha.dim(0) == height, alpha.dim(1) == width {
            reshaped = alpha.asType(.float32).reshaped([height, width, 1])
        } else if alpha.ndim == 3, alpha.dim(0) == height, alpha.dim(1) == width, alpha.dim(2) == 1 {
            reshaped = alpha.asType(.float32)
        } else {
            throw .invalidRequestStructure(details: "surface warp: alpha must match overlay shape [\(height), \(width)] or [\(height), \(width), 1]")
        }
        let valid = (MLX.isFinite(reshaped) .&& (reshaped .>= Float(0)) .&& (reshaped .<= Float(1))).all().item(Bool.self)
        guard valid else {
            throw .invalidRequestStructure(details: "surface warp: alpha values must be finite and in [0, 1]")
        }
        return reshaped
    }

    private static func warpedSourceCoordinates(
        height: Int,
        width: Int,
        spec: SurfaceWarpSpec
    ) -> WarpedCoordinateGrid {
        let xs = (MLXArray.arange(width, dtype: .float32) + Float(0.5)) / Float(width)
        let ys = (MLXArray.arange(height, dtype: .float32) + Float(0.5)) / Float(height)
        let uRow = (xs - spec.targetRect.x) / spec.targetRect.w
        let vCol = (ys - spec.targetRect.y) / spec.targetRect.h
        let uSrc = MLX.broadcast(uRow.reshaped([1, width]), to: [height, width])
        let vBase = MLX.broadcast(vCol.reshaped([height, 1]), to: [height, width])
        let centered = Float(2) * uSrc - Float(1)
        let vSrc = vBase + spec.parabolaCurvature * (centered * centered)
        let inBounds = (uSrc .>= Float(0)) .&& (uSrc .<= Float(1)) .&& (vSrc .>= Float(0)) .&& (vSrc .<= Float(1))
        return WarpedCoordinateGrid(
            uSrc: uSrc,
            vSrc: vSrc,
            inBounds: inBounds,
            baseHeight: height,
            baseWidth: width
        )
    }

    private static func computeFeatherMask(grid: WarpedCoordinateGrid, spec: SurfaceWarpSpec) -> MLXArray {
        if spec.featherPixels == 0 {
            return MLX.which(grid.inBounds, MLXArray(Float(1)), MLXArray(Float(0))).expandedDimensions(axis: -1)
        }
        let rectWpx = spec.targetRect.w * Float(grid.baseWidth)
        let rectHpx = spec.targetRect.h * Float(grid.baseHeight)
        let distX = MLX.minimum(grid.uSrc, Float(1) - grid.uSrc) * rectWpx
        let distY = MLX.minimum(grid.vSrc, Float(1) - grid.vSrc) * rectHpx
        let edgeDist = MLX.minimum(distX, distY)
        let ramp = MLX.clip(edgeDist / Float(spec.featherPixels), min: Float(0), max: Float(1))
        return MLX.which(grid.inBounds, ramp, MLXArray(Float(0))).expandedDimensions(axis: -1)
    }

    private static func bilinearSample(source: MLXArray, uSrc: MLXArray, vSrc: MLXArray) -> MLXArray {
        let outH = uSrc.dim(0)
        let outW = uSrc.dim(1)
        let srcH = source.dim(0)
        let srcW = source.dim(1)
        let channels = source.dim(2)

        let uClamped = MLX.clip(uSrc, min: Float(0), max: Float(1))
        let vClamped = MLX.clip(vSrc, min: Float(0), max: Float(1))
        let sx = MLX.clip(uClamped * Float(srcW) - Float(0.5), min: Float(0), max: Float(Swift.max(0, srcW - 1)))
        let sy = MLX.clip(vClamped * Float(srcH) - Float(0.5), min: Float(0), max: Float(Swift.max(0, srcH - 1)))

        let x0 = sx.floor().asType(.int32)
        let y0 = sy.floor().asType(.int32)
        let x1 = MLX.minimum(x0 + Int32(1), Int32(srcW - 1))
        let y1 = MLX.minimum(y0 + Int32(1), Int32(srcH - 1))
        let fx = (sx - x0.asType(.float32)).expandedDimensions(axis: -1)
        let fy = (sy - y0.asType(.float32)).expandedDimensions(axis: -1)

        let flat = source.reshaped([srcH * srcW, channels])
        let stride = Int32(srcW)
        let c00 = MLX.take(flat, (y0 * stride + x0).reshaped([-1]), axis: 0).reshaped([outH, outW, channels])
        let c01 = MLX.take(flat, (y0 * stride + x1).reshaped([-1]), axis: 0).reshaped([outH, outW, channels])
        let c10 = MLX.take(flat, (y1 * stride + x0).reshaped([-1]), axis: 0).reshaped([outH, outW, channels])
        let c11 = MLX.take(flat, (y1 * stride + x1).reshaped([-1]), axis: 0).reshaped([outH, outW, channels])

        let top = c00 * (Float(1) - fx) + c01 * fx
        let bottom = c10 * (Float(1) - fx) + c11 * fx
        return top * (Float(1) - fy) + bottom * fy
    }
}

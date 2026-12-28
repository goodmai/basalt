import BasaltCore
import Foundation
import MLX

public struct MotionGateThresholds: Sendable, Equatable, Codable {
    public var minMAE: Float
    public var maxMAE: Float
    public var roiX: Float
    public var roiY: Float
    public var roiWidth: Float
    public var roiHeight: Float
    public var maxRetries: Int
    public var seedStride: UInt64

    public init(
        minMAE: Float = 0.004,
        maxMAE: Float = 0.12,
        roi: NormalizedSurfaceRect = .fullFrame,
        maxRetries: Int = 3,
        seedStride: UInt64 = 1_009
    ) {
        self.minMAE = minMAE
        self.maxMAE = maxMAE
        self.roiX = roi.x
        self.roiY = roi.y
        self.roiWidth = roi.w
        self.roiHeight = roi.h
        self.maxRetries = maxRetries
        self.seedStride = seedStride
    }

    public var roi: NormalizedSurfaceRect {
        get { NormalizedSurfaceRect(x: roiX, y: roiY, w: roiWidth, h: roiHeight) }
        set {
            roiX = newValue.x
            roiY = newValue.y
            roiWidth = newValue.w
            roiHeight = newValue.h
        }
    }

    public func validated() throws(BasaltError) {
        guard minMAE.isFinite, maxMAE.isFinite, minMAE >= 0, minMAE <= maxMAE else {
            throw .invalidRequestStructure(details: "motion gate: require finite 0 <= minMAE <= maxMAE")
        }
        guard roiX.isFinite, roiY.isFinite, roiWidth.isFinite, roiHeight.isFinite else {
            throw .invalidRequestStructure(details: "motion gate: ROI bounds must be finite")
        }
        guard roiWidth > 0, roiHeight > 0 else {
            throw .invalidRequestStructure(details: "motion gate: ROI width and height must be positive")
        }
        guard roiX >= 0, roiY >= 0, roiX + roiWidth <= 1, roiY + roiHeight <= 1 else {
            throw .invalidRequestStructure(details: "motion gate: ROI must lie inside normalized [0, 1] bounds")
        }
        guard maxRetries >= 0 else {
            throw .invalidRequestStructure(details: "motion gate: maxRetries must be non-negative")
        }
    }
}

public enum MotionGateDecision: Sendable, Equatable, Codable {
    case accept
    case retry(nextSeed: UInt64)
    case rejectExhausted
}

public struct MotionGateOutcome: Sendable, Equatable, Codable {
    public var decision: MotionGateDecision
    public var roiMotionMAE: Float
    public var seamErrorL1: Float
    public var attempt: Int

    public init(
        decision: MotionGateDecision,
        roiMotionMAE: Float,
        seamErrorL1: Float,
        attempt: Int
    ) {
        self.decision = decision
        self.roiMotionMAE = roiMotionMAE
        self.seamErrorL1 = seamErrorL1
        self.attempt = attempt
    }
}

public enum CutsceneMotionGateMetal {
    public static func pixelROI(
        height: Int,
        width: Int,
        thresholds: MotionGateThresholds
    ) throws(BasaltError) -> (y: Range<Int>, x: Range<Int>) {
        try thresholds.validated()
        let validAxis = 1 ... Int(Int32.max)
        guard validAxis.contains(height), validAxis.contains(width) else {
            throw .invalidRequestStructure(details: "motion gate: frame dimensions must fit positive MLX axes")
        }
        let y0 = Swift.min(Swift.max(0, Int((Double(thresholds.roiY) * Double(height)).rounded())), height - 1)
        let x0 = Swift.min(Swift.max(0, Int((Double(thresholds.roiX) * Double(width)).rounded())), width - 1)
        let rawY1 = Int((Double(thresholds.roiY + thresholds.roiHeight) * Double(height)).rounded())
        let rawX1 = Int((Double(thresholds.roiX + thresholds.roiWidth) * Double(width)).rounded())
        let y1 = Swift.min(height, Swift.max(y0 + 1, rawY1))
        let x1 = Swift.min(width, Swift.max(x0 + 1, rawX1))
        return (y: y0 ..< y1, x: x0 ..< x1)
    }

    public static func evaluate(
        frames: MLXArray,
        referenceEndFrame: MLXArray? = nil,
        thresholds: MotionGateThresholds,
        baseSeed: UInt64,
        attempt: Int
    ) throws(BasaltError) -> MotionGateOutcome {
        try thresholds.validated()
        guard attempt >= 0 else {
            throw .invalidRequestStructure(details: "motion gate: attempt must be non-negative")
        }
        let framesF = try validateFramesTensor(frames)
        let frameCount = framesF.dim(0)
        let height = framesF.dim(1)
        let width = framesF.dim(2)
        let channels = framesF.dim(3)

        let targetEnd: MLXArray
        if let referenceEndFrame {
            targetEnd = try validateReferenceEndFrame(
                referenceEndFrame,
                height: height,
                width: width,
                channels: channels
            )
        } else {
            targetEnd = framesF[0]
        }

        let roi = try pixelROI(height: height, width: width, thresholds: thresholds)
        let roiNext = framesF[1..., roi.y, roi.x, 0...]
        let roiPrev = framesF[..<(frameCount - 1), roi.y, roi.x, 0...]
        let roiMotionArray = MLX.abs(roiNext - roiPrev).mean()
        let seamErrorArray = MLX.abs(framesF[frameCount - 1] - targetEnd).mean()
        let framesFiniteArray = MLX.isFinite(framesF).all()
        let targetFiniteArray = MLX.isFinite(targetEnd).all()
        MLX.eval(roiMotionArray, seamErrorArray, framesFiniteArray, targetFiniteArray)

        let roiMotionMAE = roiMotionArray.item(Float.self)
        let seamErrorL1 = seamErrorArray.item(Float.self)
        let allFinite = framesFiniteArray.item(Bool.self) && targetFiniteArray.item(Bool.self)
        let decision = decide(
            allFinite: allFinite,
            roiMotionMAE: roiMotionMAE,
            seamErrorL1: seamErrorL1,
            thresholds: thresholds,
            baseSeed: baseSeed,
            attempt: attempt
        )
        return MotionGateOutcome(
            decision: decision,
            roiMotionMAE: roiMotionMAE,
            seamErrorL1: seamErrorL1,
            attempt: attempt
        )
    }

    private static func validateFramesTensor(_ frames: MLXArray) throws(BasaltError) -> MLXArray {
        guard frames.ndim == 4 else {
            throw .invalidRequestStructure(details: "motion gate: frames must be 4D [T, H, W, C], got \(frames.ndim)D")
        }
        guard frames.dim(0) >= 2, frames.dim(1) >= 1, frames.dim(2) >= 1, frames.dim(3) >= 1 else {
            throw .invalidRequestStructure(details: "motion gate: frames require T >= 2 and H, W, C >= 1")
        }
        guard frames.dtype.isFloatingPoint else {
            throw .invalidRequestStructure(details: "motion gate: frames must have a floating-point dtype")
        }
        return frames.asType(.float32)
    }

    private static func validateReferenceEndFrame(
        _ reference: MLXArray,
        height: Int,
        width: Int,
        channels: Int
    ) throws(BasaltError) -> MLXArray {
        guard reference.dtype.isFloatingPoint else {
            throw .invalidRequestStructure(details: "motion gate: referenceEndFrame must have a floating-point dtype")
        }
        if reference.ndim == 3,
           reference.dim(0) == height,
           reference.dim(1) == width,
           reference.dim(2) == channels
        {
            return reference.asType(.float32)
        }
        if reference.ndim == 4,
           reference.dim(0) == 1,
           reference.dim(1) == height,
           reference.dim(2) == width,
           reference.dim(3) == channels
        {
            return reference[0].asType(.float32)
        }
        throw .invalidRequestStructure(
            details: "motion gate: referenceEndFrame must match [\(height), \(width), \(channels)] or [1, \(height), \(width), \(channels)]"
        )
    }

    private static func decide(
        allFinite: Bool,
        roiMotionMAE: Float,
        seamErrorL1: Float,
        thresholds: MotionGateThresholds,
        baseSeed: UInt64,
        attempt: Int
    ) -> MotionGateDecision {
        let passed = allFinite
            && roiMotionMAE.isFinite
            && seamErrorL1.isFinite
            && roiMotionMAE >= thresholds.minMAE
            && roiMotionMAE <= thresholds.maxMAE
        if passed {
            return .accept
        }
        if attempt < thresholds.maxRetries {
            let nextSeed = baseSeed &+ UInt64(attempt + 1) &* thresholds.seedStride
            return .retry(nextSeed: nextSeed)
        }
        return .rejectExhausted
    }
}

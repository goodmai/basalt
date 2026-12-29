import BasaltCore
import Foundation
import MLX

public struct CutsceneInterpolationConfig: Sendable, Equatable {
    public var factor: Int
    public var ensembleSymmetric: Bool
    public var dropTrailingEndpoint: Bool
    public var flowSearchRadius: Int

    public init(
        factor: Int = 2,
        ensembleSymmetric: Bool = true,
        dropTrailingEndpoint: Bool = true,
        flowSearchRadius: Int = 2
    ) {
        self.factor = factor
        self.ensembleSymmetric = ensembleSymmetric
        self.dropTrailingEndpoint = dropTrailingEndpoint
        self.flowSearchRadius = flowSearchRadius
    }
}

public enum CutsceneFrameInterpolator {
    private static let motionSoftArgminBeta: Float = 48.0
    private static let gradientCostWeight: Float = 0.5
    private static let displacementPenalty: Float = 0.005
    private static let maxSearchRadius: Int = 16
    private static let temporalChunkPairs: Int = 8

    public static func interpolate2x(
        _ frames: MLXArray,
        config: CutsceneInterpolationConfig = .init()
    ) throws(BasaltError) -> MLXArray {
        try validateInterpolationInput(frames, config: config)
        let frameCount = frames.dim(0)
        let height = frames.dim(1)
        let width = frames.dim(2)
        let channels = frames.dim(3)
        let source = frames.asType(.float32)
        let pairCount = frameCount - 1
        var midpointChunks: [MLXArray] = []
        var pairStart = 0
        while pairStart < pairCount {
            let pairEnd = Swift.min(pairCount, pairStart + temporalChunkPairs)
            let left = source[pairStart ..< pairEnd]
            let right = source[(pairStart + 1) ..< (pairEnd + 1)]
            let chunkMid = computeMidpoints(first: left, second: right, config: config)
            eval(chunkMid)
            midpointChunks.append(chunkMid)
            pairStart = pairEnd
        }
        let midpoints = midpointChunks.count == 1
            ? midpointChunks[0]
            : MLX.concatenated(midpointChunks, axis: 0)
        let starts = source[0 ..< pairCount]
        let interleaved = MLX.stacked([starts, midpoints], axis: 1)
            .reshaped([pairCount * 2, height, width, channels])
        if config.dropTrailingEndpoint {
            return interleaved
        }
        let trailing = source[pairCount ..< frameCount]
        return MLX.concatenated([interleaved, trailing], axis: 0)
    }

    public static func crossfadeI2VLoop(
        _ frames: MLXArray,
        overlapFrames: Int
    ) throws(BasaltError) -> MLXArray {
        try validateCrossfadeInput(frames, overlapFrames: overlapFrames)
        let frameCount = frames.dim(0)
        let source = frames.asType(.float32)
        let head = source[0 ..< overlapFrames]
        let tail = source[(frameCount - overlapFrames) ..< frameCount]
        let blended = blendLoopHead(head, over: tail)
        if overlapFrames * 2 == frameCount {
            return blended
        }
        let body = source[overlapFrames ..< (frameCount - overlapFrames)]
        return MLX.concatenated([blended, body], axis: 0)
    }

    static func closeTimedI2VLoop(_ frames: MLXArray, overlapFrames: Int) throws(BasaltError) -> MLXArray {
        try validateCrossfadeInput(frames, overlapFrames: overlapFrames)
        let source = frames.asType(.float32)
        let count = source.dim(0)
        let head = blendLoopHead(source[0 ..< overlapFrames], over: source[(count - 1) ..< count])
        return MLX.concatenated([head, source[overlapFrames ..< count]], axis: 0)
    }

    private static func blendLoopHead(_ head: MLXArray, over tail: MLXArray) -> MLXArray {
        let overlapFrames = head.dim(0)
        var alphaValues: [Float] = []
        alphaValues.reserveCapacity(overlapFrames)
        for idx in 0 ..< overlapFrames {
            let progress = (Double(idx) + 0.5) / Double(overlapFrames)
            let cosineWeight = 0.5 * (1.0 - Foundation.cos(Double.pi * progress))
            alphaValues.append(Float(cosineWeight))
        }
        let alpha = MLXArray(alphaValues).reshaped(overlapFrames, 1, 1, 1)
        return (Float(1.0) - alpha) * tail + alpha * head
    }
}

private extension CutsceneFrameInterpolator {
    static func validateInterpolationInput(
        _ frames: MLXArray,
        config: CutsceneInterpolationConfig
    ) throws(BasaltError) {
        guard config.factor == 2 else {
            throw .invalidRequestStructure(
                details: "CutsceneFrameInterpolator only supports factor == 2, got \(config.factor)"
            )
        }
        guard (0 ... maxSearchRadius).contains(config.flowSearchRadius) else {
            throw .invalidRequestStructure(
                details: "CutsceneFrameInterpolator flowSearchRadius must be in 0...\(maxSearchRadius), got \(config.flowSearchRadius)"
            )
        }
        guard frames.ndim == 4 else {
            throw .invalidRequestStructure(
                details: "CutsceneFrameInterpolator expects 4D [T, H, W, C] frames, got \(frames.ndim)D"
            )
        }
        let frameCount = frames.dim(0)
        let height = frames.dim(1)
        let width = frames.dim(2)
        let channels = frames.dim(3)
        guard frameCount >= 2, height >= 4, width >= 4, channels == 3 else {
            throw .invalidRequestStructure(
                details: "CutsceneFrameInterpolator requires T>=2, H>=4, W>=4, C==3, got [\(frameCount), \(height), \(width), \(channels)]"
            )
        }
        guard MLX.all(MLX.isFinite(frames)).item(Bool.self) else {
            throw .invalidRequestStructure(
                details: "CutsceneFrameInterpolator received non-finite frame values"
            )
        }
    }

    static func validateCrossfadeInput(
        _ frames: MLXArray,
        overlapFrames: Int
    ) throws(BasaltError) {
        guard frames.ndim == 4 else {
            throw .invalidRequestStructure(
                details: "crossfadeI2VLoop expects 4D [T, H, W, C] frames, got \(frames.ndim)D"
            )
        }
        let frameCount = frames.dim(0)
        let height = frames.dim(1)
        let width = frames.dim(2)
        let channels = frames.dim(3)
        guard frameCount >= 2, height >= 1, width >= 1, channels == 3 else {
            throw .invalidRequestStructure(
                details: "crossfadeI2VLoop requires T>=2, H>=1, W>=1, C==3, got [\(frameCount), \(height), \(width), \(channels)]"
            )
        }
        guard overlapFrames >= 1, overlapFrames <= frameCount / 2 else {
            throw .invalidRequestStructure(
                details: "crossfadeI2VLoop overlapFrames (\(overlapFrames)) must satisfy 1 <= overlapFrames <= T/2 (T=\(frameCount))"
            )
        }
        guard MLX.all(MLX.isFinite(frames)).item(Bool.self) else {
            throw .invalidRequestStructure(
                details: "crossfadeI2VLoop received non-finite frame values"
            )
        }
    }
}

private extension CutsceneFrameInterpolator {
    static func computeMidpoints(
        first: MLXArray,
        second: MLXArray,
        config: CutsceneInterpolationConfig
    ) -> MLXArray {
        if config.flowSearchRadius == 0 {
            return Float(0.5) * (first + second)
        }
        let forward = directionalMidpoint(
            first: first,
            second: second,
            radius: config.flowSearchRadius
        )
        guard config.ensembleSymmetric else {
            return forward
        }
        let backward = directionalMidpoint(
            first: second,
            second: first,
            radius: config.flowSearchRadius
        )
        return Float(0.5) * (forward + backward)
    }

    static func directionalMidpoint(
        first: MLXArray,
        second: MLXArray,
        radius: Int
    ) -> MLXArray {
        let height = first.dim(1)
        let width = first.dim(2)
        let firstFeat = padWithGradients(first, radius: radius)
        let secondFeat = padWithGradients(second, radius: radius)
        var accumulator: SoftArgminAccumulator?
        for dy in (-radius) ... radius {
            for dx in (-radius) ... radius {
                let firstShift = firstFeat[
                    0...,
                    (radius - dy) ..< (radius - dy + height),
                    (radius - dx) ..< (radius - dx + width),
                    0...
                ]
                let secondShift = secondFeat[
                    0...,
                    (radius + dy) ..< (radius + dy + height),
                    (radius + dx) ..< (radius + dx + width),
                    0...
                ]
                let logit = candidateLogit(
                    firstShift: firstShift,
                    secondShift: secondShift,
                    dy: dy,
                    dx: dx
                )
                let candidate = Float(0.5) * (
                    firstShift[0..., 0..., 0..., 0 ..< 3] + secondShift[0..., 0..., 0..., 0 ..< 3]
                )
                if accumulator == nil {
                    accumulator = SoftArgminAccumulator(logit: logit, candidate: candidate)
                } else {
                    accumulator?.merge(logit: logit, candidate: candidate)
                }
            }
        }
        return accumulator?.normalized() ?? (Float(0.5) * (first + second))
    }

    static func candidateLogit(
        firstShift: MLXArray,
        secondShift: MLXArray,
        dy: Int,
        dx: Int
    ) -> MLXArray {
        let photoCost = MLX.mean(
            MLX.abs(firstShift[0..., 0..., 0..., 0 ..< 3] - secondShift[0..., 0..., 0..., 0 ..< 3]),
            axis: -1,
            keepDims: true
        )
        let gradCost = MLX.mean(
            MLX.abs(firstShift[0..., 0..., 0..., 3 ..< 5] - secondShift[0..., 0..., 0..., 3 ..< 5]),
            axis: -1,
            keepDims: true
        )
        let penalty = displacementPenalty * Float(dy * dy + dx * dx)
        let blockCost = boxBlur3x3(photoCost + gradientCostWeight * gradCost) + penalty
        return (-motionSoftArgminBeta) * blockCost
    }
}

private extension CutsceneFrameInterpolator {
    static func padWithGradients(_ frames: MLXArray, radius: Int) -> MLXArray {
        let height = frames.dim(1)
        let width = frames.dim(2)
        let lumaWeights = MLXArray([Float(0.299), Float(0.587), Float(0.114)]).reshaped(1, 1, 1, 3)
        let luma = MLX.sum(frames * lumaWeights, axis: -1, keepDims: true)
        let paddedLuma = MLX.padded(
            luma,
            widths: [IntOrPair(0), IntOrPair(1), IntOrPair(1), IntOrPair(0)],
            mode: .edge
        )
        let gx = Float(0.5) * (
            paddedLuma[0..., 1 ..< (height + 1), 2 ..< (width + 2), 0...]
            - paddedLuma[0..., 1 ..< (height + 1), 0 ..< width, 0...]
        )
        let gy = Float(0.5) * (
            paddedLuma[0..., 2 ..< (height + 2), 1 ..< (width + 1), 0...]
            - paddedLuma[0..., 0 ..< height, 1 ..< (width + 1), 0...]
        )
        let features = MLX.concatenated([frames, gx, gy], axis: -1)
        return MLX.padded(
            features,
            widths: [IntOrPair(0), IntOrPair(radius), IntOrPair(radius), IntOrPair(0)],
            mode: .edge
        )
    }

    static func boxBlur3x3(_ tensor: MLXArray) -> MLXArray {
        let height = tensor.dim(1)
        let width = tensor.dim(2)
        let padW = MLX.padded(
            tensor,
            widths: [IntOrPair(0), IntOrPair(0), IntOrPair(1), IntOrPair(0)],
            mode: .edge
        )
        let horizontal = (
            padW[0..., 0..., 0 ..< width, 0...]
            + padW[0..., 0..., 1 ..< (width + 1), 0...]
            + padW[0..., 0..., 2 ..< (width + 2), 0...]
        ) * Float(1.0 / 3.0)
        let padH = MLX.padded(
            horizontal,
            widths: [IntOrPair(0), IntOrPair(1), IntOrPair(0), IntOrPair(0)],
            mode: .edge
        )
        return (
            padH[0..., 0 ..< height, 0..., 0...]
            + padH[0..., 1 ..< (height + 1), 0..., 0...]
            + padH[0..., 2 ..< (height + 2), 0..., 0...]
        ) * Float(1.0 / 3.0)
    }
}

private struct SoftArgminAccumulator {
    var maxLogit: MLXArray
    var numerator: MLXArray
    var denominator: MLXArray

    init(logit: MLXArray, candidate: MLXArray) {
        self.maxLogit = logit
        self.numerator = candidate
        self.denominator = MLXArray.ones(logit.shape, dtype: .float32)
    }

    mutating func merge(logit: MLXArray, candidate: MLXArray) {
        let nextMax = MLX.maximum(maxLogit, logit)
        let prevScale = MLX.exp(maxLogit - nextMax)
        let nextWeight = MLX.exp(logit - nextMax)
        numerator = numerator * prevScale + candidate * nextWeight
        denominator = denominator * prevScale + nextWeight
        maxLogit = nextMax
    }

    func normalized() -> MLXArray {
        numerator / MLX.maximum(denominator, Float(1e-8))
    }
}

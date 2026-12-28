import AVFoundation
import Foundation
import MLX
import Testing
import VideoToolbox
@testable import BasaltCore
@testable import BasaltInference

private struct ClipShape {
    let t: Int
    let h: Int
    let w: Int
    let c: Int
}

private struct ClipMetricsInput {
    let frames: [Float]
    let shape: ClipShape
    let roiY: Range<Int>
    let roiX: Range<Int>
    let referenceEnd: [Float]?
}

private struct WarpCPUInput {
    let base: [Float]
    let baseHeight: Int
    let baseWidth: Int
    let overlay: [Float]
    let overlayHeight: Int
    let overlayWidth: Int
    let alpha: [Float]?
    let spec: SurfaceWarpSpec
}

private enum CutsceneCPUReference {
    static func applyMultiplyWarp(_ input: WarpCPUInput) -> (composited: [Float], mask: [Float]) {
        let h = input.baseHeight
        let w = input.baseWidth
        let ho = input.overlayHeight
        let wo = input.overlayWidth
        let rect = input.spec.targetRect
        var composited = [Float](repeating: 0, count: h * w * 3)
        var mask = [Float](repeating: 0, count: h * w)
        for py in 0 ..< h {
            let vBase = ((Float(py) + 0.5) / Float(h) - rect.y) / rect.h
            for px in 0 ..< w {
                let uSrc = ((Float(px) + 0.5) / Float(w) - rect.x) / rect.w
                let centered = 2 * uSrc - 1
                let vSrc = vBase + input.spec.parabolaCurvature * centered * centered
                let inBounds = uSrc >= 0 && uSrc <= 1 && vSrc >= 0 && vSrc <= 1
                let feather = featherValue(uSrc: uSrc, vSrc: vSrc, inBounds: inBounds, input: input)
                let sampledRGB = sampleRGB(input.overlay, height: ho, width: wo, u: uSrc, v: vSrc)
                let sampledAlpha = input.alpha.map {
                    sampleScalar($0, height: ho, width: wo, u: uSrc, v: vSrc)
                } ?? 1
                let weight = Swift.min(Float(1), Swift.max(Float(0), feather * sampledAlpha * input.spec.opacity))
                let idx = py * w + px
                mask[idx] = weight
                for c in 0 ..< 3 {
                    let b = input.base[idx * 3 + c]
                    composited[idx * 3 + c] = b * (1 - weight) + (b * sampledRGB[c]) * weight
                }
            }
        }
        return (composited, mask)
    }

    private static func featherValue(uSrc: Float, vSrc: Float, inBounds: Bool, input: WarpCPUInput) -> Float {
        guard inBounds else { return 0 }
        guard input.spec.featherPixels > 0 else { return 1 }
        let distX = Swift.min(uSrc, 1 - uSrc) * input.spec.targetRect.w * Float(input.baseWidth)
        let distY = Swift.min(vSrc, 1 - vSrc) * input.spec.targetRect.h * Float(input.baseHeight)
        let edgeDist = Swift.min(distX, distY)
        return Swift.min(Float(1), Swift.max(Float(0), edgeDist / Float(input.spec.featherPixels)))
    }

    private static func sampleRGB(
        _ data: [Float],
        height: Int,
        width: Int,
        u: Float,
        v: Float
    ) -> [Float] {
        let coords = bilinearCoords(u: u, v: v, height: height, width: width)
        var out = [Float](repeating: 0, count: 3)
        for c in 0 ..< 3 {
            let c00 = data[(coords.y0 * width + coords.x0) * 3 + c]
            let c01 = data[(coords.y0 * width + coords.x1) * 3 + c]
            let c10 = data[(coords.y1 * width + coords.x0) * 3 + c]
            let c11 = data[(coords.y1 * width + coords.x1) * 3 + c]
            let top = c00 * (1 - coords.fx) + c01 * coords.fx
            let bot = c10 * (1 - coords.fx) + c11 * coords.fx
            out[c] = top * (1 - coords.fy) + bot * coords.fy
        }
        return out
    }

    private static func sampleScalar(
        _ data: [Float],
        height: Int,
        width: Int,
        u: Float,
        v: Float
    ) -> Float {
        let coords = bilinearCoords(u: u, v: v, height: height, width: width)
        let c00 = data[coords.y0 * width + coords.x0]
        let c01 = data[coords.y0 * width + coords.x1]
        let c10 = data[coords.y1 * width + coords.x0]
        let c11 = data[coords.y1 * width + coords.x1]
        let top = c00 * (1 - coords.fx) + c01 * coords.fx
        let bot = c10 * (1 - coords.fx) + c11 * coords.fx
        return top * (1 - coords.fy) + bot * coords.fy
    }

    private static func bilinearCoords(
        u: Float,
        v: Float,
        height: Int,
        width: Int
    ) -> (x0: Int, x1: Int, y0: Int, y1: Int, fx: Float, fy: Float) {
        let uc = Swift.min(Float(1), Swift.max(Float(0), u))
        let vc = Swift.min(Float(1), Swift.max(Float(0), v))
        let sx = Swift.min(Float(Swift.max(0, width - 1)), Swift.max(Float(0), uc * Float(width) - 0.5))
        let sy = Swift.min(Float(Swift.max(0, height - 1)), Swift.max(Float(0), vc * Float(height) - 0.5))
        let x0 = Int(Foundation.floor(sx))
        let y0 = Int(Foundation.floor(sy))
        let x1 = Swift.min(x0 + 1, width - 1)
        let y1 = Swift.min(y0 + 1, height - 1)
        return (x0, x1, y0, y1, sx - Float(x0), sy - Float(y0))
    }

    static func motionAndSeamMetrics(_ input: ClipMetricsInput) -> (roiMAE: Float, seamL1: Float) {
        let shape = input.shape
        let frameStride = shape.h * shape.w * shape.c
        var motionSum: Double = 0
        var motionCount = 0
        for t in 1 ..< shape.t {
            for y in input.roiY {
                for x in input.roiX {
                    for ch in 0 ..< shape.c {
                        let offset = (y * shape.w + x) * shape.c + ch
                        let diff = abs(input.frames[t * frameStride + offset] - input.frames[(t - 1) * frameStride + offset])
                        motionSum += Double(diff)
                        motionCount += 1
                    }
                }
            }
        }
        let lastStart = (shape.t - 1) * frameStride
        var seamSum: Double = 0
        for idx in 0 ..< frameStride {
            let target = input.referenceEnd?[idx] ?? input.frames[idx]
            seamSum += Double(abs(input.frames[lastStart + idx] - target))
        }
        return (Float(motionSum / Double(motionCount)), Float(seamSum / Double(frameStride)))
    }
}

@Suite("W41 Cutscene Stage 2/4/5 Media Warp, Motion Gate & Closed-IDR VideoToolbox (#1805, #228)", .serialized)
struct W41CutsceneMediaAndGateTests {
    private static func makeGradientRGB(height: Int, width: Int, phase: Float) -> [Float] {
        var out = [Float](repeating: 0, count: height * width * 3)
        for y in 0 ..< height {
            for x in 0 ..< width {
                let idx = (y * width + x) * 3
                let u = Float(x) / Float(Swift.max(1, width - 1))
                let v = Float(y) / Float(Swift.max(1, height - 1))
                out[idx] = Swift.min(1, Swift.max(0, 0.15 + 0.7 * u + phase * 0.05))
                out[idx + 1] = Swift.min(1, Swift.max(0, 0.2 + 0.65 * v))
                out[idx + 2] = Swift.min(1, Swift.max(0, 0.25 + 0.5 * (1 - u) * v + phase * 0.1))
            }
        }
        return out
    }

    @Test("SurfaceOverlayWarpMetal zero-curvature identity Multiply blend matches CPU float32 reference exactly")
    func surfaceWarpZeroCurvatureIdentityMultiplyParity() throws {
        let h = 10
        let w = 12
        let baseCPU = Self.makeGradientRGB(height: h, width: w, phase: 0)
        let overlayCPU = Self.makeGradientRGB(height: h, width: w, phase: 1)
        let spec = SurfaceWarpSpec(targetRect: .fullFrame, parabolaCurvature: 0, opacity: 1, featherPixels: 0)

        let result = try SurfaceOverlayWarpMetal.applyMultiplyWarp(
            base: MLXArray(baseCPU, [h, w, 3]),
            overlay: MLXArray(overlayCPU, [h, w, 3]),
            alpha: nil,
            spec: spec
        )
        #expect(result.composited.shape == [h, w, 3] && result.composited.dtype == .float32)
        #expect(result.inpaintMask.shape == [h, w, 1] && result.inpaintMask.dtype == .float32)

        let cpuRef = CutsceneCPUReference.applyMultiplyWarp(
            WarpCPUInput(
                base: baseCPU, baseHeight: h, baseWidth: w,
                overlay: overlayCPU, overlayHeight: h, overlayWidth: w,
                alpha: nil, spec: spec
            )
        )
        let gotComp = result.composited.asArray(Float.self)
        let gotMask = result.inpaintMask.asArray(Float.self)
        for idx in 0 ..< gotComp.count {
            let directMultiply = baseCPU[idx] * overlayCPU[idx]
            #expect(abs(gotComp[idx] - directMultiply) < 1e-6)
            #expect(abs(gotComp[idx] - cpuRef.composited[idx]) < 1e-6)
        }
        for idx in 0 ..< gotMask.count {
            #expect(abs(gotMask[idx] - 1) < 1e-6)
            #expect(abs(gotMask[idx] - cpuRef.mask[idx]) < 1e-6)
        }
    }

    private static func makeGradientAlpha(height: Int, width: Int) -> [Float] {
        var alpha = [Float](repeating: 0, count: height * width)
        for y in 0 ..< height {
            for x in 0 ..< width {
                alpha[y * width + x] = 0.4 + 0.6 * Float(x + y) / Float(height + width - 2)
            }
        }
        return alpha
    }

    private struct CurvedWarpCheck {
        let gotComp: [Float]
        let gotComp3D: [Float]
        let gotMask: [Float]
        let flatMask: [Float]
        let expectedComp: [Float]
        let expectedMask: [Float]
        let baseCPU: [Float]
        let opacity: Float
    }

    private static func verifyCurvedWarpOutput(_ check: CurvedWarpCheck) {
        var maxCompDiff: Float = 0
        var maxMaskDiff: Float = 0
        for idx in 0 ..< check.gotComp.count {
            maxCompDiff = Swift.max(maxCompDiff, abs(check.gotComp[idx] - check.expectedComp[idx]))
            #expect(abs(check.gotComp[idx] - check.gotComp3D[idx]) < 1e-6)
        }
        var sawSoftFeather = false
        var sawCurvatureShift = false
        for idx in 0 ..< check.gotMask.count {
            let m = check.gotMask[idx]
            #expect(m >= 0 && m <= 1)
            maxMaskDiff = Swift.max(maxMaskDiff, abs(m - check.expectedMask[idx]))
            if m > 0.01 && m < check.opacity - 0.05 { sawSoftFeather = true }
            if abs(m - check.flatMask[idx]) > 0.1 { sawCurvatureShift = true }
            if m == 0 {
                for c in 0 ..< 3 {
                    #expect(abs(check.gotComp[idx * 3 + c] - check.baseCPU[idx * 3 + c]) < 1e-6)
                }
            }
        }
        #expect(maxCompDiff < 1e-5 && maxMaskDiff < 1e-5 && sawSoftFeather && sawCurvatureShift)
    }

    @Test("SurfaceOverlayWarpMetal parabolic curvature, alpha warp, and feathered inpaint mask match CPU float32 reference")
    func surfaceWarpCurvedFeatherAndAlphaParity() throws {
        let baseCPU = Self.makeGradientRGB(height: 24, width: 32, phase: 0)
        let overlayCPU = Self.makeGradientRGB(height: 12, width: 16, phase: 2)
        let alphaCPU = Self.makeGradientAlpha(height: 12, width: 16)
        let rect = NormalizedSurfaceRect(x: 0.2, y: 0.15, w: 0.6, h: 0.65)
        let curvedSpec = SurfaceWarpSpec(targetRect: rect, parabolaCurvature: 0.18, opacity: 0.85, featherPixels: 3)
        let flatSpec = SurfaceWarpSpec(targetRect: rect, parabolaCurvature: 0, opacity: 0.85, featherPixels: 3)

        let baseMLX = MLXArray(baseCPU, [24, 32, 3])
        let overlayMLX = MLXArray(overlayCPU, [12, 16, 3])
        let curved = try SurfaceOverlayWarpMetal.applyMultiplyWarp(
            base: baseMLX, overlay: overlayMLX, alpha: MLXArray(alphaCPU, [12, 16]), spec: curvedSpec
        )
        let curved3D = try SurfaceOverlayWarpMetal.applyMultiplyWarp(
            base: baseMLX, overlay: overlayMLX, alpha: MLXArray(alphaCPU, [12, 16, 1]), spec: curvedSpec
        )
        let flat = try SurfaceOverlayWarpMetal.applyMultiplyWarp(
            base: baseMLX, overlay: overlayMLX, alpha: MLXArray(alphaCPU, [12, 16, 1]), spec: flatSpec
        )
        let cpuRef = CutsceneCPUReference.applyMultiplyWarp(
            WarpCPUInput(
                base: baseCPU, baseHeight: 24, baseWidth: 32,
                overlay: overlayCPU, overlayHeight: 12, overlayWidth: 16,
                alpha: alphaCPU, spec: curvedSpec
            )
        )
        Self.verifyCurvedWarpOutput(
            CurvedWarpCheck(
                gotComp: curved.composited.asArray(Float.self),
                gotComp3D: curved3D.composited.asArray(Float.self),
                gotMask: curved.inpaintMask.asArray(Float.self),
                flatMask: flat.inpaintMask.asArray(Float.self),
                expectedComp: cpuRef.composited,
                expectedMask: cpuRef.mask,
                baseCPU: baseCPU,
                opacity: curvedSpec.opacity
            )
        )
    }

    @Test("SurfaceOverlayWarpMetal rejects invalid ROI, non-finite curvature, bad opacity, negative feather, and invalid tensors")
    func surfaceWarpValidationThrowsBasaltError() {
        let validRGB = MLXArray.ones([4, 4, 3], dtype: .float32) * Float(0.5)
        let validSpec = SurfaceWarpSpec(targetRect: .fullFrame)

        let badSpecs: [SurfaceWarpSpec] = [
            SurfaceWarpSpec(targetRect: NormalizedSurfaceRect(x: -0.1, y: 0, w: 0.5, h: 0.5)),
            SurfaceWarpSpec(targetRect: NormalizedSurfaceRect(x: 0.6, y: 0, w: 0.5, h: 0.5)),
            SurfaceWarpSpec(targetRect: NormalizedSurfaceRect(x: 0, y: 0, w: 0, h: 0.5)),
            SurfaceWarpSpec(targetRect: NormalizedSurfaceRect(x: 0, y: .nan, w: 0.5, h: 0.5)),
            SurfaceWarpSpec(targetRect: .fullFrame, parabolaCurvature: .infinity),
            SurfaceWarpSpec(targetRect: .fullFrame, opacity: 1.2),
            SurfaceWarpSpec(targetRect: .fullFrame, opacity: -0.1),
            SurfaceWarpSpec(targetRect: .fullFrame, featherPixels: -1),
        ]
        for bad in badSpecs {
            #expect(throws: BasaltError.self) {
                _ = try SurfaceOverlayWarpMetal.applyMultiplyWarp(base: validRGB, overlay: validRGB, spec: bad)
            }
        }

        let badTensors: [MLXArray] = [
            MLXArray.ones([4, 4, 4], dtype: .float32),
            MLXArray.ones([4, 4], dtype: .float32),
            MLXArray.ones([4, 4, 3], dtype: .int32),
            MLXArray.ones([4, 4, 3], dtype: .float32) * Float(1.5),
            MLXArray([Float.nan] + [Float](repeating: 0.5, count: 47), [4, 4, 3]),
        ]
        for bad in badTensors {
            #expect(throws: BasaltError.self) {
                _ = try SurfaceOverlayWarpMetal.applyMultiplyWarp(base: bad, overlay: validRGB, spec: validSpec)
            }
        }
        #expect(throws: BasaltError.self) {
            let wrongAlpha = MLXArray.ones([3, 4], dtype: .float32)
            _ = try SurfaceOverlayWarpMetal.applyMultiplyWarp(
                base: validRGB, overlay: validRGB, alpha: wrongAlpha, spec: validSpec
            )
        }
    }
}

extension W41CutsceneMediaAndGateTests {
    private static func makeClip(
        shape: ClipShape,
        roiDeltaPerFrame: Float,
        outsideDeltaPerFrame: Float = 0
    ) -> [Float] {
        var data = [Float](repeating: 0.25, count: shape.t * shape.h * shape.w * shape.c)
        let yHalf = shape.h / 2
        let xHalf = shape.w / 2
        for f in 0 ..< shape.t {
            for y in 0 ..< shape.h {
                for x in 0 ..< shape.w {
                    let step = (y >= yHalf && x >= xHalf) ? roiDeltaPerFrame : outsideDeltaPerFrame
                    let val = 0.25 + Float(f) * step
                    let base = ((f * shape.h + y) * shape.w + x) * shape.c
                    for ch in 0 ..< shape.c { data[base + ch] = val }
                }
            }
        }
        return data
    }

    @Test("CutsceneMotionGateMetal accepts normal ROI water motion and matches CPU float32 ROI MAE and seam L1 parity")
    func motionGateAcceptAndSeamParity() throws {
        let shape = ClipShape(t: 5, h: 8, w: 8, c: 3)
        let roiRect = NormalizedSurfaceRect(x: 0.5, y: 0.5, w: 0.5, h: 0.5)
        let thresholds = MotionGateThresholds(minMAE: 0.01, maxMAE: 0.10, roi: roiRect, maxRetries: 3, seedStride: 1_009)
        let clipCPU = Self.makeClip(shape: shape, roiDeltaPerFrame: 0.04, outsideDeltaPerFrame: 0.40)
        let frames = MLXArray(clipCPU, [5, 8, 8, 3])
        let pixelROI = try CutsceneMotionGateMetal.pixelROI(height: 8, width: 8, thresholds: thresholds)
        #expect(pixelROI.y == 4 ..< 8 && pixelROI.x == 4 ..< 8)

        let loopOutcome = try CutsceneMotionGateMetal.evaluate(
            frames: frames, referenceEndFrame: nil, thresholds: thresholds, baseSeed: 42, attempt: 0
        )
        let loopRef = CutsceneCPUReference.motionAndSeamMetrics(
            ClipMetricsInput(frames: clipCPU, shape: shape, roiY: pixelROI.y, roiX: pixelROI.x, referenceEnd: nil)
        )
        #expect(loopOutcome.decision == .accept && loopOutcome.attempt == 0)
        #expect(abs(loopOutcome.roiMotionMAE - loopRef.roiMAE) < 1e-6)
        #expect(abs(loopOutcome.roiMotionMAE - 0.04) < 1e-6)
        #expect(abs(loopOutcome.seamErrorL1 - loopRef.seamL1) < 1e-6)

        let refEndCPU = [Float](repeating: 0.55, count: 8 * 8 * 3)
        let transitionOutcome = try CutsceneMotionGateMetal.evaluate(
            frames: frames,
            referenceEndFrame: MLXArray(refEndCPU, [8, 8, 3]),
            thresholds: thresholds,
            baseSeed: 42,
            attempt: 1
        )
        let transition4D = try CutsceneMotionGateMetal.evaluate(
            frames: frames,
            referenceEndFrame: MLXArray(refEndCPU, [1, 8, 8, 3]),
            thresholds: thresholds,
            baseSeed: 42,
            attempt: 1
        )
        let transRef = CutsceneCPUReference.motionAndSeamMetrics(
            ClipMetricsInput(frames: clipCPU, shape: shape, roiY: pixelROI.y, roiX: pixelROI.x, referenceEnd: refEndCPU)
        )
        #expect(transitionOutcome.decision == .accept && transitionOutcome == transition4D)
        #expect(abs(transitionOutcome.seamErrorL1 - transRef.seamL1) < 1e-6)
    }

    @Test("CutsceneMotionGateMetal rejects static, exploded, and NaN clips with deterministic retry seeds and fail-closed exhaustion")
    func motionGateRejectRetryExhaustedAndNaNFailClosed() throws {
        let clipShape = ClipShape(t: 4, h: 6, w: 6, c: 3)
        let roiRect = NormalizedSurfaceRect(x: 0.5, y: 0.5, w: 0.5, h: 0.5)
        let thresholds = MotionGateThresholds(minMAE: 0.01, maxMAE: 0.10, roi: roiRect, maxRetries: 2, seedStride: 1_009)

        let staticClip = MLXArray(Self.makeClip(shape: clipShape, roiDeltaPerFrame: 0), [4, 6, 6, 3])
        let retry0 = try CutsceneMotionGateMetal.evaluate(
            frames: staticClip, thresholds: thresholds, baseSeed: 100, attempt: 0
        )
        let retry1 = try CutsceneMotionGateMetal.evaluate(
            frames: staticClip, thresholds: thresholds, baseSeed: 100, attempt: 1
        )
        let exhausted = try CutsceneMotionGateMetal.evaluate(
            frames: staticClip, thresholds: thresholds, baseSeed: 100, attempt: 2
        )
        #expect(retry0.decision == .retry(nextSeed: 1_109) && retry0.roiMotionMAE == 0 && retry0.seamErrorL1 == 0)
        #expect(retry1.decision == .retry(nextSeed: 2_118))
        #expect(exhausted.decision == .rejectExhausted && exhausted.attempt == 2)

        let explodedClip = MLXArray(Self.makeClip(shape: clipShape, roiDeltaPerFrame: 0.35), [4, 6, 6, 3])
        let exploded = try CutsceneMotionGateMetal.evaluate(
            frames: explodedClip, thresholds: thresholds, baseSeed: UInt64.max - 10, attempt: 0
        )
        let expectedWrapped = (UInt64.max - 10) &+ 1_009
        #expect(exploded.decision == .retry(nextSeed: expectedWrapped) && exploded.roiMotionMAE > thresholds.maxMAE)

        var nanInROI = Self.makeClip(shape: clipShape, roiDeltaPerFrame: 0.04)
        nanInROI[(1 * 6 + 4) * 6 * 3 + 4 * 3] = .nan
        let nanRetry = try CutsceneMotionGateMetal.evaluate(
            frames: MLXArray(nanInROI, [4, 6, 6, 3]), thresholds: thresholds, baseSeed: 7, attempt: 0
        )
        let nanReject = try CutsceneMotionGateMetal.evaluate(
            frames: MLXArray(nanInROI, [4, 6, 6, 3]), thresholds: thresholds, baseSeed: 7, attempt: 2
        )
        #expect(nanRetry.decision == .retry(nextSeed: 1_016) && nanRetry.roiMotionMAE.isNaN)
        #expect(nanReject.decision == .rejectExhausted && nanReject.roiMotionMAE.isNaN)

        var nanOutsideROI = Self.makeClip(shape: clipShape, roiDeltaPerFrame: 0.04)
        nanOutsideROI[1 * 6 * 6 * 3] = .nan
        let outsideFailClosed = try CutsceneMotionGateMetal.evaluate(
            frames: MLXArray(nanOutsideROI, [4, 6, 6, 3]), thresholds: thresholds, baseSeed: 7, attempt: 0
        )
        #expect(outsideFailClosed.decision == .retry(nextSeed: 1_016))
    }

    @Test("CutsceneMotionGateMetal rejects invalid shapes, dtypes, attempts, and threshold bounds")
    func motionGateValidationThrowsBasaltError() {
        let valid = MLXArray.ones([3, 4, 4, 3], dtype: .float32) * Float(0.5)
        let validThresholds = MotionGateThresholds()

        #expect(throws: BasaltError.self) {
            _ = try CutsceneMotionGateMetal.evaluate(
                frames: MLXArray.ones([1, 4, 4, 3], dtype: .float32),
                thresholds: validThresholds, baseSeed: 1, attempt: 0
            )
        }
        #expect(throws: BasaltError.self) {
            _ = try CutsceneMotionGateMetal.evaluate(
                frames: MLXArray.ones([3, 4, 4, 3], dtype: .int32),
                thresholds: validThresholds, baseSeed: 1, attempt: 0
            )
        }
        #expect(throws: BasaltError.self) {
            _ = try CutsceneMotionGateMetal.evaluate(
                frames: valid,
                referenceEndFrame: MLXArray.ones([4, 5, 3], dtype: .float32),
                thresholds: validThresholds, baseSeed: 1, attempt: 0
            )
        }
        #expect(throws: BasaltError.self) {
            _ = try CutsceneMotionGateMetal.evaluate(
                frames: valid, thresholds: validThresholds, baseSeed: 1, attempt: -1
            )
        }
        let badThresholds: [MotionGateThresholds] = [
            MotionGateThresholds(minMAE: 0.2, maxMAE: 0.1),
            MotionGateThresholds(minMAE: -0.01, maxMAE: 0.1),
            MotionGateThresholds(roi: NormalizedSurfaceRect(x: 0.8, y: 0, w: 0.3, h: 0.5)),
            MotionGateThresholds(maxRetries: -1),
        ]
        for bad in badThresholds {
            #expect(throws: BasaltError.self) {
                _ = try CutsceneMotionGateMetal.evaluate(
                    frames: valid, thresholds: bad, baseSeed: 1, attempt: 0
                )
            }
        }
    }
}

extension W41CutsceneMediaAndGateTests {
    @Test("AVAssetWriterMP4Muxer closed-IDR VideoToolbox settings disable B-frames, set GOP 15, and select H.264 High or HEVC Main")
    func closedIDRVideoToolboxCompressionProperties() throws {
        let h264Profile = CutsceneVideoEncodingProfile(
            dimensions: VideoDimensions(width: 1_280, height: 720),
            fps: 24,
            bitRate: 8_000_000,
            codec: .h264High,
            keyframePolicy: .closedIDR(gopSize: 15, forcedIDRFrames: [0, 160, 320])
        )
        #expect(!h264Profile.allowFrameReordering && h264Profile.gopSize == 15)

        let h264Settings = try AVAssetWriterMP4Muxer.videoCompressionProperties(for: h264Profile)
        #expect((h264Settings[AVVideoCodecKey] as? AVVideoCodecType) == .h264)
        #expect((h264Settings[AVVideoWidthKey] as? Int) == 1_280)
        #expect((h264Settings[AVVideoHeightKey] as? Int) == 720)
        let h264Comp = try #require(h264Settings[AVVideoCompressionPropertiesKey] as? [String: Any])
        #expect((h264Comp[AVVideoMaxKeyFrameIntervalKey] as? Int) == 15)
        #expect((h264Comp[AVVideoAllowFrameReorderingKey] as? Bool) == false)
        #expect((h264Comp[AVVideoProfileLevelKey] as? String) == AVVideoProfileLevelH264HighAutoLevel)
        #expect((h264Comp[AVVideoAverageBitRateKey] as? Int) == 8_000_000)
        #expect((h264Comp[AVVideoExpectedSourceFrameRateKey] as? Int) == 24)

        let hevcProfile = CutsceneVideoEncodingProfile(
            dimensions: VideoDimensions(width: 832, height: 480),
            fps: 24,
            codec: .hevc,
            keyframePolicy: .closedIDR(gopSize: 15, forcedIDRFrames: [0, 160])
        )
        let hevcSettings = try AVAssetWriterMP4Muxer.videoCompressionProperties(for: hevcProfile)
        #expect((hevcSettings[AVVideoCodecKey] as? AVVideoCodecType) == .hevc)
        let hevcComp = try #require(hevcSettings[AVVideoCompressionPropertiesKey] as? [String: Any])
        #expect((hevcComp[AVVideoMaxKeyFrameIntervalKey] as? Int) == 15)
        #expect((hevcComp[AVVideoAllowFrameReorderingKey] as? Bool) == false)
        #expect((hevcComp[AVVideoProfileLevelKey] as? String) == (kVTProfileLevel_HEVC_Main_AutoLevel as String))

        let tmpURL = FileManager.default.temporaryDirectory.appending(path: "cutscene-idr-\(UUID().uuidString).mp4")
        defer { try? FileManager.default.removeItem(at: tmpURL) }
        let writer = try AVAssetWriter(outputURL: tmpURL, fileType: .mp4)
        let input = try AVAssetWriterMP4Muxer.makeCutsceneVideoInput(for: h264Profile)
        #expect(writer.canAdd(input))
    }

    @Test("AVAssetWriterMP4Muxer marks segment-boundary frames like 160 and 320 as forced IDR even when gopSize 15 does not divide them")
    func forcedIDRSegmentBoundariesAndValidation() {
        let profile = CutsceneVideoEncodingProfile(
            dimensions: VideoDimensions(width: 832, height: 480),
            fps: 24,
            codec: .h264High,
            keyframePolicy: .closedIDR(gopSize: 15, forcedIDRFrames: [0, 160, 320])
        )
        #expect(AVAssetWriterMP4Muxer.isForcedIDR(frameIndex: 0, profile: profile))
        #expect(AVAssetWriterMP4Muxer.isForcedIDR(frameIndex: 15, profile: profile))
        #expect(AVAssetWriterMP4Muxer.isForcedIDR(frameIndex: 150, profile: profile))
        #expect(AVAssetWriterMP4Muxer.isForcedIDR(frameIndex: 160, profile: profile))
        #expect(AVAssetWriterMP4Muxer.isForcedIDR(frameIndex: 165, profile: profile))
        #expect(AVAssetWriterMP4Muxer.isForcedIDR(frameIndex: 320, profile: profile))
        #expect(!AVAssetWriterMP4Muxer.isForcedIDR(frameIndex: 1, profile: profile))
        #expect(!AVAssetWriterMP4Muxer.isForcedIDR(frameIndex: 159, profile: profile))
        #expect(!AVAssetWriterMP4Muxer.isForcedIDR(frameIndex: 161, profile: profile))
        #expect(!AVAssetWriterMP4Muxer.isForcedIDR(frameIndex: -1, profile: profile))

        let badProfiles: [CutsceneVideoEncodingProfile] = [
            CutsceneVideoEncodingProfile(dimensions: VideoDimensions(width: 0, height: 480)),
            CutsceneVideoEncodingProfile(dimensions: VideoDimensions(width: 832, height: 480), fps: 0),
            CutsceneVideoEncodingProfile(dimensions: VideoDimensions(width: 832, height: 480), bitRate: 0),
            CutsceneVideoEncodingProfile(
                dimensions: VideoDimensions(width: 832, height: 480),
                keyframePolicy: .closedIDR(gopSize: 0)
            ),
            CutsceneVideoEncodingProfile(
                dimensions: VideoDimensions(width: 832, height: 480),
                keyframePolicy: .closedIDR(gopSize: 15, forcedIDRFrames: [-5])
            ),
        ]
        for bad in badProfiles {
            #expect(throws: BasaltError.self) {
                _ = try AVAssetWriterMP4Muxer.videoCompressionProperties(for: bad)
            }
        }
    }
}

import Foundation
import MLX
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("W41 Cutscene Stage 4/5 2x interpolator, feathered tiled upscaler, area downsample, HQDN3D and 35mm grain (#1805)", .serialized)
struct W41CutsceneMasteringKernelsTests {
    @Test("interpolate2x emits 81->161 with dropTrailingEndpoint=false, 81->160 with dropTrailingEndpoint=true, and concatenates segments seamlessly")
    func interpolate2xFrameCountsAndHalfOpenConcatenation() throws {
        let frames81 = CutsceneMasteringTestFixtures.temporalRampFrames(count: 81, height: 4, width: 4)
        let fullConfig = CutsceneInterpolationConfig(
            factor: 2,
            ensembleSymmetric: true,
            dropTrailingEndpoint: false,
            flowSearchRadius: 1
        )
        let out161 = try CutsceneFrameInterpolator.interpolate2x(frames81, config: fullConfig)
        #expect(out161.shape == [161, 4, 4, 3])
        #expect(out161.dtype == .float32)
        #expect(MLX.all(MLX.isFinite(out161)).item(Bool.self))

        let halfOpenConfig = CutsceneInterpolationConfig(
            factor: 2,
            ensembleSymmetric: true,
            dropTrailingEndpoint: true,
            flowSearchRadius: 1
        )
        let out160 = try CutsceneFrameInterpolator.interpolate2x(frames81, config: halfOpenConfig)
        #expect(out160.shape == [160, 4, 4, 3])
        #expect(CutsceneMasteringTestFixtures.maxAbsDiff(out161[0 ..< 160], out160) < 1e-6)
        #expect(CutsceneMasteringTestFixtures.maxAbsDiff(out161[0], frames81[0]) < 1e-6)
        #expect(CutsceneMasteringTestFixtures.maxAbsDiff(out161[160], frames81[80]) < 1e-6)

        let nineFrames = CutsceneMasteringTestFixtures.temporalRampFrames(count: 9, height: 4, width: 4)
        let segA = try CutsceneFrameInterpolator.interpolate2x(nineFrames[0 ..< 5], config: halfOpenConfig)
        let segB = try CutsceneFrameInterpolator.interpolate2x(nineFrames[4 ..< 9], config: halfOpenConfig)
        let whole = try CutsceneFrameInterpolator.interpolate2x(nineFrames, config: halfOpenConfig)
        #expect(segA.shape == [8, 4, 4, 3] && segB.shape == [8, 4, 4, 3] && whole.shape == [16, 4, 4, 3])
        let joined = MLX.concatenated([segA, segB], axis: 0)
        #expect(CutsceneMasteringTestFixtures.maxAbsDiff(joined, whole) < 1e-5)
    }

    @Test("interpolate2x guarantees ensemble symmetry midpoint(A,B)==midpoint(B,A) within 1e-5, tracks panning motion, and matches CPU reference (#228)")
    func interpolate2xEnsembleSymmetryAndCPUReferenceParity() throws {
        let (frameA, frameB, expectedMid) = CutsceneMasteringTestFixtures.panningWaveTriple(height: 8, width: 8)
        let forwardPair = MLX.stacked([frameA, frameB], axis: 0)
        let reversePair = MLX.stacked([frameB, frameA], axis: 0)

        let config = CutsceneInterpolationConfig(
            factor: 2,
            ensembleSymmetric: true,
            dropTrailingEndpoint: false,
            flowSearchRadius: 2
        )
        let outAB = try CutsceneFrameInterpolator.interpolate2x(forwardPair, config: config)
        let outBA = try CutsceneFrameInterpolator.interpolate2x(reversePair, config: config)
        #expect(CutsceneMasteringTestFixtures.maxAbsDiff(outAB[1], outBA[1]) < 1e-5)

        let cpuMid = CutsceneMasteringCPUReference.midpoint2x(
            frameA: frameA.asArray(Float.self),
            frameB: frameB.asArray(Float.self),
            height: 8,
            width: 8,
            radius: 2
        )
        let gpuMid = outAB[1].asArray(Float.self)
        #expect(CutsceneMasteringTestFixtures.maxAbsDiff(gpuMid, cpuMid) < 1e-4)

        let interiorErr = CutsceneMasteringTestFixtures.maxAbsDiff(
            outAB[1][2 ..< 6, 2 ..< 6, 0...],
            expectedMid[2 ..< 6, 2 ..< 6, 0...]
        )
        let naiveErr = CutsceneMasteringTestFixtures.maxAbsDiff(
            (Float(0.5) * (frameA + frameB))[2 ..< 6, 2 ..< 6, 0...],
            expectedMid[2 ..< 6, 2 ..< 6, 0...]
        )
        #expect(interiorErr < 0.02 && interiorErr < naiveErr * 0.1)

        let zeroRadius = CutsceneInterpolationConfig(
            factor: 2,
            ensembleSymmetric: false,
            dropTrailingEndpoint: false,
            flowSearchRadius: 0
        )
        let outZero = try CutsceneFrameInterpolator.interpolate2x(forwardPair, config: zeroRadius)
        #expect(CutsceneMasteringTestFixtures.maxAbsDiff(outZero[1], Float(0.5) * (frameA + frameB)) < 1e-6)
    }

    @Test("interpolate2x rejects invalid shapes, unsupported factors, bad search radius, and non-finite inputs")
    func interpolate2xValidationRejectsInvalidInputs() {
        let valid = CutsceneMasteringTestFixtures.temporalRampFrames(count: 3, height: 4, width: 4)
        #expect(throws: BasaltError.self) {
            _ = try CutsceneFrameInterpolator.interpolate2x(valid, config: CutsceneInterpolationConfig(factor: 4))
        }
        #expect(throws: BasaltError.self) {
            _ = try CutsceneFrameInterpolator.interpolate2x(valid, config: CutsceneInterpolationConfig(flowSearchRadius: -1))
        }
        #expect(throws: BasaltError.self) {
            _ = try CutsceneFrameInterpolator.interpolate2x(valid[0 ..< 1])
        }
        #expect(throws: BasaltError.self) {
            _ = try CutsceneFrameInterpolator.interpolate2x(MLXArray.zeros([2, 3, 4, 3], dtype: .float32))
        }
        #expect(throws: BasaltError.self) {
            _ = try CutsceneFrameInterpolator.interpolate2x(MLXArray.zeros([2, 4, 4, 4], dtype: .float32))
        }
        #expect(throws: BasaltError.self) {
            let bad = MLXArray([Float.nan] + [Float](repeating: 0.5, count: 2 * 4 * 4 * 3 - 1), [2, 4, 4, 3])
            _ = try CutsceneFrameInterpolator.interpolate2x(bad)
        }
    }

    @Test("crossfadeI2VLoop produces smooth bounded loop closure and rejects invalid overlap counts")
    func crossfadeI2VLoopSmoothnessAndValidation() throws {
        let ramp = CutsceneMasteringTestFixtures.temporalRampFrames(count: 24, height: 4, width: 4)
        #expect(CutsceneMasteringTestFixtures.maxAbsDiff(ramp[0], ramp[23]) > 0.95)

        let looped = try CutsceneFrameInterpolator.crossfadeI2VLoop(ramp, overlapFrames: 6)
        #expect(looped.shape == [18, 4, 4, 3] && MLX.all(MLX.isFinite(looped)).item(Bool.self))
        #expect(CutsceneMasteringTestFixtures.maxAbsDiff(looped[0], looped[17]) < 0.08)

        var maxStep: Float = 0.0
        for idx in 0 ..< 18 {
            let nextIdx = (idx + 1) % 18
            maxStep = Swift.max(maxStep, CutsceneMasteringTestFixtures.maxAbsDiff(looped[idx], looped[nextIdx]))
        }
        #expect(maxStep < 0.25)

        let halfLoop = try CutsceneFrameInterpolator.crossfadeI2VLoop(ramp[0 ..< 8], overlapFrames: 4)
        #expect(halfLoop.shape == [4, 4, 4, 3] && MLX.all(MLX.isFinite(halfLoop)).item(Bool.self))

        for badOverlap in [-2, 0, 13, 24] {
            #expect(throws: BasaltError.self) {
                _ = try CutsceneFrameInterpolator.crossfadeI2VLoop(ramp, overlapFrames: badOverlap)
            }
        }
        #expect(throws: BasaltError.self) {
            _ = try CutsceneFrameInterpolator.crossfadeI2VLoop(ramp[0], overlapFrames: 2)
        }
    }
}

extension W41CutsceneMasteringKernelsTests {
    @Test("tiledUpscale 2x2 overlapping feathered upscale matches full-frame upscale within 1e-5 on constant and linear ramp images")
    func tiledUpscaleZeroSeamProofOnConstantAndLinearRamp() throws {
        let constant = CutsceneMasteringTestFixtures.constantFrame(height: 16, width: 16, rgb: (0.25, 0.55, 0.85))
        let ramp = CutsceneMasteringTestFixtures.linearRampFrame(height: 16, width: 16)
        let plan2x2 = TileGridPlan(tileRows: 2, tileCols: 2, overlap: 4, scaleFactor: 4)

        let fullConst = CutsceneMasteringTestFixtures.bilinearUpscale(constant, scale: 4)
        let tiledConst = try CutsceneMasteringKernels.tiledUpscale(constant, plan: plan2x2) { tile in
            CutsceneMasteringTestFixtures.bilinearUpscale(tile, scale: 4)
        }
        #expect(tiledConst.shape == [64, 64, 3])
        #expect(CutsceneMasteringTestFixtures.maxAbsDiff(tiledConst, fullConst) < 1e-5)

        let fullRamp = CutsceneMasteringTestFixtures.bilinearUpscale(ramp, scale: 4)
        let tiledRamp = try CutsceneMasteringKernels.tiledUpscale(ramp, plan: plan2x2) { tile in
            CutsceneMasteringTestFixtures.bilinearUpscale(tile, scale: 4)
        }
        #expect(tiledRamp.shape == [64, 64, 3])
        #expect(CutsceneMasteringTestFixtures.maxAbsDiff(tiledRamp, fullRamp) < 1e-5)

        let ramp18 = CutsceneMasteringTestFixtures.linearRampFrame(height: 18, width: 18)
        let plan3x3 = TileGridPlan(tileRows: 3, tileCols: 3, overlap: 4, scaleFactor: 2)
        let fullRamp18 = CutsceneMasteringTestFixtures.bilinearUpscale(ramp18, scale: 2)
        let tiledRamp18 = try CutsceneMasteringKernels.tiledUpscale(ramp18, plan: plan3x3) { tile in
            CutsceneMasteringTestFixtures.bilinearUpscale(tile, scale: 2)
        }
        #expect(CutsceneMasteringTestFixtures.maxAbsDiff(tiledRamp18, fullRamp18) < 1e-5)

        let singlePlan = TileGridPlan(tileRows: 1, tileCols: 1, overlap: 0, scaleFactor: 2)
        let singleTile = try CutsceneMasteringKernels.tiledUpscale(ramp, plan: singlePlan) { tile in
            CutsceneMasteringTestFixtures.bilinearUpscale(tile, scale: 2)
        }
        #expect(singleTile.shape == [32, 32, 3])
        #expect(throws: BasaltError.self) {
            _ = try CutsceneMasteringKernels.tiledUpscale(
                ramp,
                plan: TileGridPlan(tileRows: 0, tileCols: 2, overlap: 4, scaleFactor: 2)
            ) { $0 }
        }
        #expect(throws: BasaltError.self) {
            _ = try CutsceneMasteringKernels.tiledUpscale(ramp, plan: plan2x2) { $0 }
        }
    }

    @Test("areaDownsample matches CPU 4x->1x exact block-mean parity, fractional bin parity, and [0,1] clamping")
    func areaDownsampleCPUParityAndFractionalBins() throws {
        let frame16 = CutsceneMasteringTestFixtures.nonUniformFrame(height: 16, width: 16)
        let down4 = try CutsceneMasteringKernels.areaDownsample(frame16, targetHeight: 4, targetWidth: 4)
        #expect(down4.shape == [4, 4, 3] && down4.dtype == .float32)
        let cpuDown4 = CutsceneMasteringCPUReference.areaDownsample(
            frame: frame16.asArray(Float.self),
            height: 16,
            width: 16,
            channels: 3,
            targetHeight: 4,
            targetWidth: 4
        )
        #expect(CutsceneMasteringTestFixtures.maxAbsDiff(down4.asArray(Float.self), cpuDown4) < 1e-5)

        let frame10 = CutsceneMasteringTestFixtures.nonUniformFrame(height: 10, width: 10)
        let downFrac = try CutsceneMasteringKernels.areaDownsample(frame10, targetHeight: 4, targetWidth: 3)
        #expect(downFrac.shape == [4, 3, 3])
        let cpuFrac = CutsceneMasteringCPUReference.areaDownsample(
            frame: frame10.asArray(Float.self),
            height: 10,
            width: 10,
            channels: 3,
            targetHeight: 4,
            targetWidth: 3
        )
        #expect(CutsceneMasteringTestFixtures.maxAbsDiff(downFrac.asArray(Float.self), cpuFrac) < 1e-5)

        let outOfRange = MLXArray([Float](repeating: 1.5, count: 4 * 4 * 3), [4, 4, 3])
        let clamped = try CutsceneMasteringKernels.areaDownsample(outOfRange, targetHeight: 4, targetWidth: 4)
        #expect(clamped.asArray(Float.self).allSatisfy { Swift.abs($0 - 1.0) < 1e-6 })

        #expect(throws: BasaltError.self) {
            _ = try CutsceneMasteringKernels.areaDownsample(frame10, targetHeight: 12, targetWidth: 4)
        }
        #expect(throws: BasaltError.self) {
            _ = try CutsceneMasteringKernels.areaDownsample(frame10, targetHeight: 0, targetWidth: 4)
        }
    }
}

extension W41CutsceneMasteringKernelsTests {
    @Test("temporalDenoiseHQDN3D reduces synthetic temporal noise variance and preserves exact identity at zero strength")
    func temporalDenoiseHQDN3DVarianceReductionAndIdentity() throws {
        let base = MLXArray([Float](repeating: 0.5, count: 12 * 8 * 8 * 3), [12, 8, 8, 3])
        let noise = MLXRandom.normal([12, 8, 8, 3], dtype: .float32, key: MLXRandom.key(1805)) * Float(0.08)
        let noisy = MLX.clip(base + noise, min: Float(0), max: Float(1))

        let identity = try CutsceneMasteringKernels.temporalDenoiseHQDN3D(
            noisy,
            lumaSpatial: 0.0,
            lumaTemporal: 0.0
        )
        #expect(CutsceneMasteringTestFixtures.maxAbsDiff(identity, noisy) == 0.0)

        let denoised = try CutsceneMasteringKernels.temporalDenoiseHQDN3D(
            noisy,
            lumaSpatial: 1.5,
            lumaTemporal: 4.0
        )
        #expect(denoised.shape == noisy.shape && MLX.all(MLX.isFinite(denoised)).item(Bool.self))
        let noisyVar = CutsceneMasteringTestFixtures.temporalVariance(noisy)
        #expect(CutsceneMasteringTestFixtures.temporalVariance(denoised) < noisyVar * 0.45)

        let temporalOnly = try CutsceneMasteringKernels.temporalDenoiseHQDN3D(
            noisy,
            lumaSpatial: 0.0,
            lumaTemporal: 4.0
        )
        #expect(CutsceneMasteringTestFixtures.temporalVariance(temporalOnly) < noisyVar * 0.65)

        #expect(throws: BasaltError.self) {
            _ = try CutsceneMasteringKernels.temporalDenoiseHQDN3D(noisy, lumaSpatial: -0.1, lumaTemporal: 1.0)
        }
        #expect(throws: BasaltError.self) {
            _ = try CutsceneMasteringKernels.temporalDenoiseHQDN3D(noisy, lumaSpatial: 1.0, lumaTemporal: .nan)
        }
    }

    @Test("applyFilmGrain35mm is bit-exact identity at strength 0, bit-exact for equal seeds, distinct across seeds, zero-mean, and clamped [0,1]")
    func applyFilmGrain35mmDeterminismZeroMeanAndBounds() throws {
        let gray = MLXArray([Float](repeating: 0.5, count: 4 * 16 * 16 * 3), [4, 16, 16, 3])
        let identity = try CutsceneMasteringKernels.applyFilmGrain35mm(gray, strength: 0.0, seed: 1805)
        let grayBits = gray.asArray(Float.self).map(\.bitPattern)
        #expect(identity.asArray(Float.self).map(\.bitPattern) == grayBits)

        let grainA = try CutsceneMasteringKernels.applyFilmGrain35mm(gray, strength: 0.05, seed: 1805)
        let grainB = try CutsceneMasteringKernels.applyFilmGrain35mm(gray, strength: 0.05, seed: 1805)
        let grainOther = try CutsceneMasteringKernels.applyFilmGrain35mm(gray, strength: 0.05, seed: 1806)
        let bitsA = grainA.asArray(Float.self).map(\.bitPattern)
        #expect(bitsA == grainB.asArray(Float.self).map(\.bitPattern))
        #expect(bitsA != grainOther.asArray(Float.self).map(\.bitPattern))

        let valuesA = grainA.asArray(Float.self)
        let meanA = valuesA.reduce(Double(0)) { $0 + Double($1) } / Double(valuesA.count)
        #expect(Swift.abs(meanA - 0.5) < 1e-4)
        #expect(CutsceneMasteringTestFixtures.maxAbsDiff(grainA, gray) > 0.01)

        let extremes = MLX.concatenated(
            [MLXArray.zeros([2, 8, 8, 3], dtype: .float32), MLXArray.ones([2, 8, 8, 3], dtype: .float32)],
            axis: 0
        )
        let strong = try CutsceneMasteringKernels.applyFilmGrain35mm(extremes, strength: 2.0, seed: 99)
        #expect(strong.asArray(Float.self).allSatisfy { $0.isFinite && $0 >= 0.0 && $0 <= 1.0 })

        #expect(throws: BasaltError.self) {
            _ = try CutsceneMasteringKernels.applyFilmGrain35mm(gray, strength: -0.05, seed: 1)
        }
    }
}

private enum CutsceneMasteringTestFixtures {
    static func temporalRampFrames(count: Int, height: Int, width: Int) -> MLXArray {
        var values = [Float](repeating: 0.0, count: count * height * width * 3)
        let denom = Float(Swift.max(1, count - 1))
        for t in 0 ..< count {
            let level = Float(t) / denom
            for y in 0 ..< height {
                for x in 0 ..< width {
                    let base = ((t * height + y) * width + x) * 3
                    values[base] = level
                    values[base + 1] = Swift.min(1.0, level * 0.8 + 0.1)
                    values[base + 2] = Swift.max(0.0, 1.0 - level)
                }
            }
        }
        return MLXArray(values, [count, height, width, 3])
    }

    static func panningWaveTriple(height: Int, width: Int) -> (MLXArray, MLXArray, MLXArray) {
        (
            waveFrame(height: height, width: width, shiftY: 0.0, shiftX: 0.0),
            waveFrame(height: height, width: width, shiftY: 2.0, shiftX: 2.0),
            waveFrame(height: height, width: width, shiftY: 1.0, shiftX: 1.0)
        )
    }

    private static func waveFrame(height: Int, width: Int, shiftY: Double, shiftX: Double) -> MLXArray {
        var values = [Float](repeating: 0.0, count: height * width * 3)
        for y in 0 ..< height {
            for x in 0 ..< width {
                let yy = Double(y) - shiftY
                let xx = Double(x) - shiftX
                let base = (y * width + x) * 3
                values[base] = Float(0.5 + 0.45 * Foundation.sin(0.9 * xx + 0.4 * yy))
                values[base + 1] = Float(0.5 + 0.45 * Foundation.cos(0.7 * yy - 0.5 * xx))
                values[base + 2] = Float(0.5 + 0.45 * Foundation.sin(0.6 * (xx + yy)))
            }
        }
        return MLXArray(values, [height, width, 3])
    }

    static func constantFrame(height: Int, width: Int, rgb: (Float, Float, Float)) -> MLXArray {
        var values = [Float](repeating: 0.0, count: height * width * 3)
        for idx in 0 ..< (height * width) {
            values[idx * 3] = rgb.0
            values[idx * 3 + 1] = rgb.1
            values[idx * 3 + 2] = rgb.2
        }
        return MLXArray(values, [height, width, 3])
    }

    static func linearRampFrame(height: Int, width: Int) -> MLXArray {
        var values = [Float](repeating: 0.0, count: height * width * 3)
        let denomY = Float(Swift.max(1, height - 1))
        let denomX = Float(Swift.max(1, width - 1))
        for y in 0 ..< height {
            for x in 0 ..< width {
                let base = (y * width + x) * 3
                values[base] = Float(y) / denomY
                values[base + 1] = Float(x) / denomX
                values[base + 2] = 0.5 * (Float(y) / denomY + Float(x) / denomX)
            }
        }
        return MLXArray(values, [height, width, 3])
    }

    static func nonUniformFrame(height: Int, width: Int) -> MLXArray {
        var values = [Float](repeating: 0.0, count: height * width * 3)
        for y in 0 ..< height {
            for x in 0 ..< width {
                let base = (y * width + x) * 3
                values[base] = Float((y * 7 + x * 3) % 19) / 18.0
                values[base + 1] = Float((y * 5 + x * 11) % 23) / 22.0
                values[base + 2] = Float((y * 13 + x * 2) % 17) / 16.0
            }
        }
        return MLXArray(values, [height, width, 3])
    }

    static func bilinearUpscale(_ frame: MLXArray, scale: Int) -> MLXArray {
        let height = frame.dim(0)
        let width = frame.dim(1)
        let channels = frame.dim(2)
        let outH = height * scale
        let outW = width * scale
        let wy = bilinearMatrix(inputLength: height, outputLength: outH, scale: scale)
        let wx = bilinearMatrix(inputLength: width, outputLength: outW, scale: scale)
        let passY = MLX.matmul(wy, frame.asType(.float32).reshaped([height, width * channels]))
            .reshaped([outH, width, channels])
        return MLX.matmul(passY.transposed(0, 2, 1), wx.transposed()).transposed(0, 2, 1)
    }

    static func bilinearMatrix(inputLength: Int, outputLength: Int, scale: Int) -> MLXArray {
        var weights = [Float](repeating: 0.0, count: outputLength * inputLength)
        for outIdx in 0 ..< outputLength {
            let srcPos = (Double(outIdx) + 0.5) / Double(scale) - 0.5
            let clamped = Swift.min(Double(inputLength - 1), Swift.max(0.0, srcPos))
            let low = Int(Foundation.floor(clamped))
            let high = Swift.min(inputLength - 1, low + 1)
            let frac = Float(clamped - Double(low))
            weights[outIdx * inputLength + low] += (1.0 - frac)
            weights[outIdx * inputLength + high] += frac
        }
        return MLXArray(weights, [outputLength, inputLength])
    }

    static func maxAbsDiff(_ lhs: MLXArray, _ rhs: MLXArray) -> Float {
        maxAbsDiff(lhs.asType(.float32).asArray(Float.self), rhs.asType(.float32).asArray(Float.self))
    }

    static func maxAbsDiff(_ lhs: [Float], _ rhs: [Float]) -> Float {
        precondition(lhs.count == rhs.count)
        var maxDiff: Float = 0.0
        for idx in lhs.indices {
            maxDiff = Swift.max(maxDiff, Swift.abs(lhs[idx] - rhs[idx]))
        }
        return maxDiff
    }

    static func temporalVariance(_ frames: MLXArray) -> Double {
        let count = frames.dim(0)
        let spatial = frames.dim(1) * frames.dim(2) * frames.dim(3)
        let flat = frames.asType(.float32).asArray(Float.self)
        var totalVariance = 0.0
        for pixel in 0 ..< spatial {
            var sum = 0.0
            for t in 0 ..< count { sum += Double(flat[t * spatial + pixel]) }
            let mean = sum / Double(count)
            var sq = 0.0
            for t in 0 ..< count {
                let d = Double(flat[t * spatial + pixel]) - mean
                sq += d * d
            }
            totalVariance += sq / Double(count)
        }
        return totalVariance / Double(spatial)
    }
}

private enum CutsceneMasteringCPUReference {
    private struct MidpointState {
        var maxLogit: [Float]
        var den: [Float]
        var num: [Float]
    }

    private struct MidpointContext {
        let featA: [Float]
        let featB: [Float]
        let height: Int
        let width: Int
    }

    private struct GridShift {
        let dy: Int
        let dx: Int
    }

    static func midpoint2x(
        frameA: [Float],
        frameB: [Float],
        height: Int,
        width: Int,
        radius: Int
    ) -> [Float] {
        let fwd = directionalMidpoint(first: frameA, second: frameB, height: height, width: width, radius: radius)
        let bwd = directionalMidpoint(first: frameB, second: frameA, height: height, width: width, radius: radius)
        var out = [Float](repeating: 0.0, count: fwd.count)
        for idx in out.indices { out[idx] = 0.5 * (fwd[idx] + bwd[idx]) }
        return out
    }

    static func areaDownsample(
        frame: [Float],
        height: Int,
        width: Int,
        channels: Int,
        targetHeight: Int,
        targetWidth: Int
    ) -> [Float] {
        let ratioY = Double(height) / Double(targetHeight)
        let ratioX = Double(width) / Double(targetWidth)
        var out = [Float](repeating: 0.0, count: targetHeight * targetWidth * channels)
        for oy in 0 ..< targetHeight {
            let yLo = Double(oy) * ratioY
            let yHi = Double(oy + 1) * ratioY
            for ox in 0 ..< targetWidth {
                let xLo = Double(ox) * ratioX
                let xHi = Double(ox + 1) * ratioX
                for c in 0 ..< channels {
                    var sum = 0.0
                    var weightSum = 0.0
                    for iy in 0 ..< height {
                        let wy = Swift.max(0.0, Swift.min(yHi, Double(iy + 1)) - Swift.max(yLo, Double(iy)))
                        if wy <= 0.0 { continue }
                        for ix in 0 ..< width {
                            let wx = Swift.max(0.0, Swift.min(xHi, Double(ix + 1)) - Swift.max(xLo, Double(ix)))
                            if wx <= 0.0 { continue }
                            let w = wy * wx
                            sum += w * Double(frame[(iy * width + ix) * channels + c])
                            weightSum += w
                        }
                    }
                    let val = weightSum > 0.0 ? Float(sum / weightSum) : 0.0
                    out[(oy * targetWidth + ox) * channels + c] = Swift.min(1.0, Swift.max(0.0, val))
                }
            }
        }
        return out
    }

    private static func directionalMidpoint(
        first: [Float],
        second: [Float],
        height: Int,
        width: Int,
        radius: Int
    ) -> [Float] {
        let ctx = MidpointContext(
            featA: extractFeatures(first, height: height, width: width),
            featB: extractFeatures(second, height: height, width: width),
            height: height,
            width: width
        )
        let pixels = height * width
        var state = MidpointState(
            maxLogit: [Float](repeating: -Float.greatestFiniteMagnitude, count: pixels),
            den: [Float](repeating: 0.0, count: pixels),
            num: [Float](repeating: 0.0, count: pixels * 3)
        )
        for dy in (-radius) ... radius {
            for dx in (-radius) ... radius {
                let shift = GridShift(dy: dy, dx: dx)
                let raw = shiftCostGrid(ctx: ctx, shift: shift)
                let blurred = boxBlur3x3(raw, height: height, width: width)
                accumulateShift(state: &state, ctx: ctx, blurred: blurred, shift: shift)
            }
        }
        var out = [Float](repeating: 0.0, count: pixels * 3)
        for pIdx in 0 ..< pixels {
            let d = Swift.max(state.den[pIdx], Float(1e-8))
            for c in 0 ..< 3 { out[pIdx * 3 + c] = state.num[pIdx * 3 + c] / d }
        }
        return out
    }
}

private extension CutsceneMasteringCPUReference {
    static func shiftCostGrid(ctx: MidpointContext, shift: GridShift) -> [Float] {
        var raw = [Float](repeating: 0.0, count: ctx.height * ctx.width)
        for y in 0 ..< ctx.height {
            let ay = Swift.min(ctx.height - 1, Swift.max(0, y - shift.dy))
            let by = Swift.min(ctx.height - 1, Swift.max(0, y + shift.dy))
            for x in 0 ..< ctx.width {
                let ax = Swift.min(ctx.width - 1, Swift.max(0, x - shift.dx))
                let bx = Swift.min(ctx.width - 1, Swift.max(0, x + shift.dx))
                let aIdx = (ay * ctx.width + ax) * 5
                let bIdx = (by * ctx.width + bx) * 5
                let photo = (
                    Swift.abs(ctx.featA[aIdx] - ctx.featB[bIdx])
                    + Swift.abs(ctx.featA[aIdx + 1] - ctx.featB[bIdx + 1])
                    + Swift.abs(ctx.featA[aIdx + 2] - ctx.featB[bIdx + 2])
                ) / 3.0
                let grad = (
                    Swift.abs(ctx.featA[aIdx + 3] - ctx.featB[bIdx + 3])
                    + Swift.abs(ctx.featA[aIdx + 4] - ctx.featB[bIdx + 4])
                ) * 0.5
                raw[y * ctx.width + x] = photo + 0.5 * grad
            }
        }
        return raw
    }

    static func accumulateShift(
        state: inout MidpointState,
        ctx: MidpointContext,
        blurred: [Float],
        shift: GridShift
    ) {
        let penalty = Float(0.005) * Float(shift.dy * shift.dy + shift.dx * shift.dx)
        for y in 0 ..< ctx.height {
            let ay = Swift.min(ctx.height - 1, Swift.max(0, y - shift.dy))
            let by = Swift.min(ctx.height - 1, Swift.max(0, y + shift.dy))
            for x in 0 ..< ctx.width {
                let pIdx = y * ctx.width + x
                let logit = Float(-48.0) * (blurred[pIdx] + penalty)
                let nextMax = Swift.max(state.maxLogit[pIdx], logit)
                let prevScale = state.den[pIdx] > 0 ? Foundation.exp(state.maxLogit[pIdx] - nextMax) : 0.0
                let nextWeight = Foundation.exp(logit - nextMax)
                let ax = Swift.min(ctx.width - 1, Swift.max(0, x - shift.dx))
                let bx = Swift.min(ctx.width - 1, Swift.max(0, x + shift.dx))
                let aBase = (ay * ctx.width + ax) * 5
                let bBase = (by * ctx.width + bx) * 5
                for c in 0 ..< 3 {
                    let cand = Float(0.5) * (ctx.featA[aBase + c] + ctx.featB[bBase + c])
                    state.num[pIdx * 3 + c] = state.num[pIdx * 3 + c] * prevScale + cand * nextWeight
                }
                state.den[pIdx] = state.den[pIdx] * prevScale + nextWeight
                state.maxLogit[pIdx] = nextMax
            }
        }
    }

    static func extractFeatures(_ rgb: [Float], height: Int, width: Int) -> [Float] {
        var luma = [Float](repeating: 0.0, count: height * width)
        for idx in 0 ..< (height * width) {
            luma[idx] = 0.299 * rgb[idx * 3] + 0.587 * rgb[idx * 3 + 1] + 0.114 * rgb[idx * 3 + 2]
        }
        var features = [Float](repeating: 0.0, count: height * width * 5)
        for y in 0 ..< height {
            let yPrev = Swift.max(0, y - 1)
            let yNext = Swift.min(height - 1, y + 1)
            for x in 0 ..< width {
                let xPrev = Swift.max(0, x - 1)
                let xNext = Swift.min(width - 1, x + 1)
                let pIdx = y * width + x
                features[pIdx * 5] = rgb[pIdx * 3]
                features[pIdx * 5 + 1] = rgb[pIdx * 3 + 1]
                features[pIdx * 5 + 2] = rgb[pIdx * 3 + 2]
                features[pIdx * 5 + 3] = 0.5 * (luma[y * width + xNext] - luma[y * width + xPrev])
                features[pIdx * 5 + 4] = 0.5 * (luma[yNext * width + x] - luma[yPrev * width + x])
            }
        }
        return features
    }

    static func boxBlur3x3(_ grid: [Float], height: Int, width: Int) -> [Float] {
        var horiz = [Float](repeating: 0.0, count: height * width)
        for y in 0 ..< height {
            for x in 0 ..< width {
                let x0 = Swift.max(0, x - 1)
                let x2 = Swift.min(width - 1, x + 1)
                horiz[y * width + x] = (grid[y * width + x0] + grid[y * width + x] + grid[y * width + x2]) / 3.0
            }
        }
        var out = [Float](repeating: 0.0, count: height * width)
        for y in 0 ..< height {
            let y0 = Swift.max(0, y - 1)
            let y2 = Swift.min(height - 1, y + 1)
            for x in 0 ..< width {
                out[y * width + x] = (horiz[y0 * width + x] + horiz[y * width + x] + horiz[y2 * width + x]) / 3.0
            }
        }
        return out
    }
}

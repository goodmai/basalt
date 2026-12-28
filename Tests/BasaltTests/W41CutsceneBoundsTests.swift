import MLX
import Testing
@testable import BasaltCore
@testable import BasaltInference

extension W41CutsceneMasteringKernelsTests {
    @Test func rejectsOversizedPlansBeforeTransformOrAllocation() {
        let frame = MLXArray.zeros([2, 2, 3])
        for grid in [1, 2] {
            for factor in [Int.max, Int(Int32.max)] {
                let plan = TileGridPlan(tileRows: grid, tileCols: grid, scaleFactor: factor)
                #expect(throws: BasaltError.self) {
                    _ = try CutsceneMasteringKernels.tiledUpscale(frame, plan: plan) { input in
                        Issue.record("The transform ran with an invalid scale")
                        return input
                    }
                }
            }
        }
        let strip = MLXArray.zeros([1, 65_536, 3])
        #expect(throws: BasaltError.self) {
            _ = try CutsceneMasteringKernels.areaDownsample(strip, targetHeight: 1, targetWidth: 65_535)
        }
    }

    @Test func motionGateChecksAxesBeforeRounding() throws {
        for size in [Int.max, Int(Int32.max) + 1] {
            #expect(throws: BasaltError.self) {
                _ = try CutsceneMotionGateMetal.pixelROI(height: size, width: 1, thresholds: .init())
            }
            #expect(throws: BasaltError.self) {
                _ = try CutsceneMotionGateMetal.pixelROI(height: 1, width: size, thresholds: .init())
            }
        }
        let limit = Int(Int32.max)
        let roi = try CutsceneMotionGateMetal.pixelROI(height: limit, width: limit, thresholds: .init())
        #expect(roi.x == 0 ..< limit && roi.y == 0 ..< limit)
    }
}

extension W41CutsceneMediaAndGateTests {
    @Test func rejectsRoundedOriginOutsideFrame() {
        for origin: Float in [0, 1] {
            let rect = NormalizedSurfaceRect(x: origin, y: 1 - origin, w: 1e-21, h: 1e-21)
            #expect(throws: BasaltError.self) { try rect.validated() }
        }
    }

    @Test func narrowRectCannotPoisonBilinearIndicesOrAlpha() throws {
        let base = MLXArray.ones([2, 2, 3])
        let overlay = MLXArray.zeros([2, 2, 3])
        for width: Float in [1e-21, .leastNormalMagnitude] {
            let rect = NormalizedSurfaceRect(x: 0, y: 0, w: width, h: 1)
            for feather in [0, 1] {
                let output = try SurfaceOverlayWarpMetal.applyMultiplyWarp(
                    base: base,
                    overlay: overlay,
                    alpha: feather == 0 ? nil : MLXArray.ones([2, 2]),
                    spec: SurfaceWarpSpec(targetRect: rect, featherPixels: feather)
                )
                #expect(output.composited.asArray(Float.self) == [Float](repeating: 1, count: 12))
                #expect(output.inpaintMask.asArray(Float.self) == [Float](repeating: 0, count: 4))
            }
        }
    }
}

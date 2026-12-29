import Foundation
import MLX
import Testing
@testable import BasaltInference

@Suite("Timed I2V loop closure (#1805)", .serialized)
struct W42CutsceneSeamTests {
    @Test("An isolated flash near the end is emitted only once")
    func preservesClosedSeam() throws {
        var rgb = [Float](repeating: 0, count: 16 * 3)
        rgb[12 * 3] = 1
        let frames = MLXArray(rgb, [16, 1, 1, 3])
        let closed = try CutsceneFrameInterpolator.closeTimedI2VLoop(frames, overlapFrames: 4)
        #expect(closed.shape == frames.shape)
        #expect(closed.asArray(Float.self) == rgb)
    }

    @Test("Only the head fades from the final frame on a fixed timeline", arguments: [4, 8, 12, 16, 96, 160, 240])
    func respectsPresentationTimes(count: Int) throws {
        let overlap = min(4, count / 4)
        let rgb = (0 ..< count * 3).map { Float(($0 * 7) % 31) / 30 }
        let frames = MLXArray(rgb, [count, 1, 1, 3])
        let closed = try CutsceneFrameInterpolator.closeTimedI2VLoop(frames, overlapFrames: overlap)
        try #require(closed.shape == frames.shape)
        let actual = closed.asArray(Float.self)
        #expect(actual.dropFirst(overlap * 3) == rgb.dropFirst(overlap * 3))
        for offset in 0 ..< overlap * 3 {
            let phase = (Double(offset / 3) + 0.5) / Double(overlap)
            let alpha = Float(0.5 - 0.5 * cos(Double.pi * phase))
            let last = rgb[rgb.count - 3 + offset % 3]
            let expected = last + (rgb[offset] - last) * alpha
            #expect(abs(actual[offset] - expected) < 1e-6)
        }
    }
}

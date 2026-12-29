import AVFoundation
import BasaltCore
import CoreMedia
import CoreVideo
import Foundation
import Testing
@testable import BasaltInference

@Suite("Cutscene IDR proof from compressed MP4 samples", .serialized)
struct CutsceneIDRVerifierTests {
    @Test("Reject malformed lengths, mixed slices, non-reference AVC IDR and HEVC open GOP pictures")
    func nalBoundaries() {
        func classify(_ payload: [UInt8], codec: CutsceneCodec = .h264High, size: Int = 1) -> Bool? {
            CutsceneIDRVerifier.isIDR(CMReadOnlyDataBlockBuffer(Data(payload)), lengthBytes: size, codec: codec)
        }

        #expect(classify([2, 0x67, 1, 2, 0x65, 1, 2, 0x65, 1]) == true)
        #expect(classify([0, 2, 0x41, 1], size: 2) == false)
        #expect(classify([3, 38, 1, 0x80], codec: .hevc) == true)
        #expect(classify([3, 40, 1, 0x80], codec: .hevc) == true)
        #expect(classify([3, 42, 1, 0x80], codec: .hevc) == false)
        #expect(classify([3, 38, 0, 0x80], codec: .hevc) == nil)
        #expect(classify([2, 0x05, 0]) == nil)
        #expect(classify([2, 0x67, 1]) == nil)
        #expect(classify([2, 0x65, 1, 2, 0x41, 1]) == nil)
        #expect(classify([0, 0, 2, 0x65, 1], size: 3) == nil)
        #expect(classify([0xff, 0xff, 0xff, 0xff], size: 4) == nil)
        #expect(classify([0, 0, 0, 2, 0x65], size: 4) == nil)
        #expect(classify([0, 0, 0, 2, 0x65, 1, 0], size: 4) == nil)
    }

    @Test("Inspect actual encoded samples, reject incorrect timelines and extra claimed IDRs", arguments: CutsceneCodec.allCases)
    func encodedSamples(_ codec: CutsceneCodec) async throws {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("cutscene-idr-\(UUID().uuidString).mp4")
        defer { try? FileManager.default.removeItem(at: url) }
        let profile = CutsceneVideoEncodingProfile(
            dimensions: VideoDimensions(width: 128, height: 128),
            fps: 30,
            codec: codec,
            keyframePolicy: .closedIDR(gopSize: 15, forcedIDRFrames: [0, 15, 30])
        )
        try await Self.fixture(url, profile: profile, frames: 34)
        try await CutsceneIDRVerifier.verify(url, profile: profile, frameCount: 34)
        var wrong = profile
        wrong.forcedIDRFrames.insert(16)
        await #expect(throws: BasaltError.self) {
            try await CutsceneIDRVerifier.verify(url, profile: wrong, frameCount: 34)
        }
        await #expect(throws: BasaltError.self) {
            try await CutsceneIDRVerifier.verify(url, profile: profile, frameCount: 33)
        }
        var wrongRate = profile
        wrongRate.fps = 24
        await #expect(throws: BasaltError.self) {
            try await CutsceneIDRVerifier.verify(url, profile: wrongRate, frameCount: 34)
        }
    }

    private static func fixture(_ url: URL, profile: CutsceneVideoEncodingProfile, frames: Int) async throws {
        let writer = try AVAssetWriter(outputURL: url, fileType: .mp4)
        let input = try AVAssetWriterMP4Muxer.makeCutsceneVideoInput(for: profile)
        guard writer.canAdd(input) else { throw BasaltError.inferenceError("No compatible video writer") }
        let attributes = CVPixelBufferCreationAttributes(
            pixelFormatType: CVPixelFormatType(rawValue: kCVPixelFormatType_32BGRA),
            size: CVImageSize(width: profile.width, height: profile.height)
        )
        let receiver = writer.inputPixelBufferReceiver(for: input, pixelBufferAttributes: attributes)
        try writer.start()
        writer.startSession(atSourceTime: .zero)
        var buffer = try CVMutablePixelBuffer(attributes)
        buffer.accessUnsafeMutableRawPlaneBytes { planes in
            for plane in planes {
                plane.bytes.initializeMemory(as: UInt8.self, repeating: 0x7f)
            }
        }
        let frozen = CVReadOnlyPixelBuffer(buffer)
        for index in 0 ..< frames {
            let pts = CMTime(value: Int64(index), timescale: CMTimeScale(profile.fps))
            try await receiver.append(frozen, with: pts)
        }
        receiver.finish()
        await writer.finishWriting()
        if let error = writer.error { throw error }
    }
}

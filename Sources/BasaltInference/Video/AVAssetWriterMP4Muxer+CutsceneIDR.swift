import AVFoundation
import BasaltCore
import CoreMedia
import Foundation
import VideoToolbox

public enum CutsceneCodec: String, Sendable, Equatable, Codable, CaseIterable {
    case h264High = "h264_high"
    case hevc = "hevc"
}

public struct CutsceneKeyframePolicy: Sendable, Equatable, Codable {
    public var gopSize: Int
    public var allowFrameReordering: Bool
    public var forcedIDRFrames: Set<Int>

    public init(
        gopSize: Int = 15,
        allowFrameReordering: Bool = false,
        forcedIDRFrames: Set<Int> = []
    ) {
        self.gopSize = gopSize
        self.allowFrameReordering = allowFrameReordering
        self.forcedIDRFrames = forcedIDRFrames
    }

    public static func closedIDR(
        gopSize: Int = 15,
        forcedIDRFrames: Set<Int> = []
    ) -> CutsceneKeyframePolicy {
        CutsceneKeyframePolicy(
            gopSize: gopSize,
            allowFrameReordering: false,
            forcedIDRFrames: forcedIDRFrames
        )
    }
}

public struct CutsceneVideoEncodingProfile: Sendable, Equatable, Codable {
    public var width: Int
    public var height: Int
    public var fps: Int
    public var bitRate: Int
    public var gopSize: Int
    public var allowFrameReordering: Bool
    public var codec: CutsceneCodec
    public var forcedIDRFrames: Set<Int>

    public init(
        dimensions: VideoDimensions,
        fps: Int = 24,
        bitRate: Int? = nil,
        codec: CutsceneCodec = .h264High,
        keyframePolicy: CutsceneKeyframePolicy = .closedIDR()
    ) {
        self.width = dimensions.width
        self.height = dimensions.height
        self.fps = fps
        self.bitRate = Self.resolveBitRate(dimensions: dimensions, fps: fps, explicit: bitRate)
        self.gopSize = keyframePolicy.gopSize
        self.allowFrameReordering = keyframePolicy.allowFrameReordering
        self.codec = codec
        self.forcedIDRFrames = keyframePolicy.forcedIDRFrames
    }

    public func validated() throws(BasaltError) {
        guard width > 0, height > 0 else {
            throw .invalidRequestStructure(details: "cutscene video profile: width and height must be positive")
        }
        let (pixels, overflow) = width.multipliedReportingOverflow(by: height)
        guard !overflow, pixels <= ImageInput.maxPixels else {
            throw .invalidRequestStructure(details: "cutscene video profile: dimensions \(width)x\(height) exceed capacity")
        }
        guard fps > 0, CMTimeScale(exactly: fps) != nil else {
            throw .invalidRequestStructure(details: "cutscene video profile: fps must be positive and fit CMTimeScale")
        }
        guard bitRate > 0 else {
            throw .invalidRequestStructure(details: "cutscene video profile: bitRate must be positive")
        }
        guard gopSize > 0 else {
            throw .invalidRequestStructure(details: "cutscene video profile: gopSize must be positive")
        }
        guard forcedIDRFrames.allSatisfy({ $0 >= 0 }) else {
            throw .invalidRequestStructure(details: "cutscene video profile: forcedIDRFrames must be non-negative")
        }
    }

    private static func resolveBitRate(dimensions: VideoDimensions, fps: Int, explicit: Int?) -> Int {
        if let explicit {
            return explicit
        }
        guard dimensions.width > 0, dimensions.height > 0 else {
            return 256_000
        }
        let estimated = Double(dimensions.width) * Double(dimensions.height) * Double(Swift.max(1, fps)) * 0.5
        let bounded = Swift.min(estimated, Double(Int.max / 2))
        return Swift.max(256_000, Int(bounded))
    }
}

extension AVAssetWriterMP4Muxer {
    package static func videoCompressionProperties(
        for profile: CutsceneVideoEncodingProfile
    ) throws(BasaltError) -> [String: Any] {
        try profile.validated()
        let codecType: AVVideoCodecType
        let profileLevel: String
        switch profile.codec {
        case .h264High:
            codecType = .h264
            profileLevel = AVVideoProfileLevelH264HighAutoLevel
        case .hevc:
            codecType = .hevc
            profileLevel = kVTProfileLevel_HEVC_Main_AutoLevel as String
        }
        let compression: [String: Any] = [
            AVVideoAverageBitRateKey: profile.bitRate,
            AVVideoExpectedSourceFrameRateKey: profile.fps,
            AVVideoMaxKeyFrameIntervalKey: profile.gopSize,
            AVVideoAllowFrameReorderingKey: profile.allowFrameReordering,
            AVVideoProfileLevelKey: profileLevel,
        ]
        return [
            AVVideoCodecKey: codecType,
            AVVideoWidthKey: profile.width,
            AVVideoHeightKey: profile.height,
            AVVideoCompressionPropertiesKey: compression,
        ]
    }

    package static func isForcedIDR(frameIndex: Int, profile: CutsceneVideoEncodingProfile) -> Bool {
        guard frameIndex >= 0 else {
            return false
        }
        if frameIndex == 0 || profile.forcedIDRFrames.contains(frameIndex) {
            return true
        }
        return profile.gopSize > 0 && frameIndex.isMultiple(of: profile.gopSize)
    }

    package static func makeCutsceneVideoInput(
        for profile: CutsceneVideoEncodingProfile
    ) throws(BasaltError) -> AVAssetWriterInput {
        let settings = try videoCompressionProperties(for: profile)
        return AVAssetWriterInput(mediaType: .video, outputSettings: settings)
    }
}

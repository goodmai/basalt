import AVFoundation
import BasaltCore
import CoreMedia
import Foundation

package enum CutsceneIDRVerifier {
    package static func verify(
        _ url: URL,
        profile: CutsceneVideoEncodingProfile,
        frameCount: Int
    ) async throws(BasaltError) {
        try profile.validated()
        guard url.isFileURL, frameCount > 0, !profile.allowFrameReordering,
              let fps = CMTimeScale(exactly: profile.fps),
              profile.forcedIDRFrames.allSatisfy({ $0 < frameCount }) else {
            throw .invalidRequestStructure(details: "Invalid cutscene IDR verification request")
        }
        do {
            try Task.checkCancellation()
            let asset = AVURLAsset(url: url)
            let tracks = try await asset.loadTracks(withMediaType: .video)
            guard tracks.count == 1, let track = tracks.first else {
                throw failure("expected exactly one video track")
            }
            let reader = try AVAssetReader(asset: asset)
            let output = AVAssetReaderTrackOutput(track: track, outputSettings: nil)
            let provider = reader.outputProvider(for: output)
            try reader.start()
            defer { reader.cancelReading() }
            var index = 0
            var lastIDR = 0
            while let next = try await provider.next() {
                try Task.checkCancellation()
                if case .markerOnly = next.content, next.duration == .zero { continue }
                guard index < frameCount, let frame = CMReadySampleBuffer<CMReadOnlyDataBlockBuffer>(next) else {
                    throw failure("unexpected sample at frame \(index)")
                }
                let idr = try inspect(frame, profile: profile, fps: fps, index: index)
                if idr { lastIDR = index }
                guard index - lastIDR < profile.gopSize else {
                    throw failure("GOP exceeds \(profile.gopSize) at frame \(index)")
                }
                index += 1
            }
            try Task.checkCancellation()
            guard index == frameCount else { throw failure("expected \(frameCount) frames, found \(index)") }
        } catch is CancellationError {
            throw .cancelled
        } catch let error as BasaltError {
            throw error
        } catch {
            throw failure(error.localizedDescription)
        }
    }

    private static func inspect(
        _ frame: CMReadySampleBuffer<CMReadOnlyDataBlockBuffer>,
        profile: CutsceneVideoEncodingProfile,
        fps: CMTimeScale,
        index: Int
    ) throws(BasaltError) -> Bool {
        let format = frame.formatDescription
        let tick = CMTime(value: Int64(index), timescale: fps)
        guard frame.sampleCount == 1, format.mediaType == .video,
              format.mediaSubType == (profile.codec == .hevc ? .hevc : .h264),
              Int(format.dimensions.width) == profile.width, Int(format.dimensions.height) == profile.height,
              let header = format.nalUnitHeaderLength,
              frame.presentationTimeStamp == tick,
              !frame.decodeTimeStamp.isValid || frame.decodeTimeStamp == tick,
              frame.duration == CMTime(value: 1, timescale: fps) else {
            throw failure("unexpected format or timing at frame \(index)")
        }
        let flags = frame.sampleProperties[0].attachments
        guard !flags.doNotDisplay,
              let idr = isIDR(frame.content, lengthBytes: header, codec: profile.codec) else {
            throw failure("missing or malformed picture at frame \(index)")
        }
        if idr {
            guard !flags.isNotSync, !flags.isPartialSync, flags.dependsOnOthers != true else {
                throw failure("IDR is not independently decodable at frame \(index)")
            }
        } else if index == 0 || profile.forcedIDRFrames.contains(index) {
            throw failure("missing required IDR at frame \(index)")
        }
        return idr
    }

    static func isIDR(
        _ bytes: CMReadOnlyDataBlockBuffer,
        lengthBytes: Int,
        codec: CutsceneCodec
    ) -> Bool? {
        if let result = bytes.withContiguousStorageIfAvailable({ buffer in
            isIDR(buffer.bindMemory(to: UInt8.self).span, lengthBytes: lengthBytes, codec: codec)
        }) {
            return result
        }
        var copy = [UInt8](repeating: 0, count: bytes.count)
        guard copy.withUnsafeMutableBytes({ bytes.copyBytes(to: $0) }) == bytes.count else { return nil }
        return isIDR(copy.span, lengthBytes: lengthBytes, codec: codec)
    }

    private static func isIDR(_ bytes: Span<UInt8>, lengthBytes: Int, codec: CutsceneCodec) -> Bool? {
        guard lengthBytes == 1 || lengthBytes == 2 || lengthBytes == 4 else { return nil }
        var offset = 0
        var picture: Bool?
        while offset < bytes.count {
            guard bytes.count - offset >= lengthBytes else { return nil }
            var size = 0
            for _ in 0 ..< lengthBytes {
                size = size << 8 | Int(bytes[offset])
                offset += 1
            }
            let hevc = codec == .hevc
            guard size > (hevc ? 2 : 1), size <= bytes.count - offset else { return nil }
            guard let kind = nal(bytes[offset], bytes[offset + 1], codec: codec) else { return nil }
            if kind != .metadata {
                let idr = kind == .idr
                if let picture, picture != idr { return nil }
                picture = idr
            }
            offset += size
        }
        return picture
    }

    private enum NAL { case metadata, idr, otherPicture }

    private static func nal(_ first: UInt8, _ second: UInt8, codec: CutsceneCodec) -> NAL? {
        guard first & 0x80 == 0 else { return nil }
        if codec == .h264High {
            switch first & 0x1f {
            case 5 where first & 0x60 != 0: return .idr
            case 1: return .otherPicture
            case 6 ... 13: return .metadata
            default: return nil
            }
        }
        guard first & 1 == 0, (1 ... 7).contains(second) else { return nil }
        switch first >> 1 {
        case 19, 20: return second == 1 ? .idr : nil
        case 0 ... 9, 16 ... 18, 21: return .otherPicture
        case 32 ... 40: return .metadata
        default: return nil
        }
    }

    private static func failure(_ message: String) -> BasaltError {
        .modelInferenceError(details: "Cutscene MP4 verification failed: \(message)")
    }
}

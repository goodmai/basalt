import AVFoundation
import BasaltCore
import CoreMedia
import CoreVideo
import Foundation
import MLX

private struct FramePostParams {
    let denoise: Float
    let grain: Float
    let seed: UInt64
    let frameIndex: Int
}

extension CutscenePipelineOrchestrator {
    package static func streamDenoiseFrame(
        _ frame1HWC: MLXArray,
        previousDenoised: inout MLXArray?,
        strength: Float
    ) throws(BasaltError) -> MLXArray {
        guard strength > 0.0 else {
            previousDenoised = frame1HWC
            return frame1HWC
        }
        let spatial = try CutsceneMasteringKernels.temporalDenoiseHQDN3D(
            frame1HWC,
            lumaSpatial: strength * 0.5,
            lumaTemporal: 0.0
        )
        let denoised: MLXArray
        if let prev = previousDenoised {
            let pair = MLX.concatenated([prev, spatial], axis: 0)
            denoised = try CutsceneMasteringKernels.temporalDenoiseHQDN3D(
                pair,
                lumaSpatial: 0.0,
                lumaTemporal: strength
            )[1 ..< 2]
        } else {
            denoised = spatial
        }
        eval(denoised)
        previousDenoised = denoised
        return denoised
    }

    package static func frameGrainSeed(baseSeed: UInt64, frameIndex: Int) -> UInt64 {
        baseSeed ^ (UInt64(frameIndex) &* 0x9E37_79B9_7F4A_7C15)
    }

    func streamMasterAndMuxSegment(
        _ segment: CutsceneAcceptedSegment,
        mastering: CutsceneMasteringSpec,
        tilePlan: TileGridPlan,
        outDir: URL,
        clearCache: Bool
    ) async throws(BasaltError) -> (URL, CutsceneSegmentProvenance) {
        let codec: CutsceneCodec = mastering.codec == "hevc_videotoolbox" ? .hevc : .h264High
        let outDims = VideoDimensions(width: mastering.outputWidth, height: mastering.outputHeight)
        let localIDRs = Set(segment.planned.idrFrames.map { $0 - segment.planned.startTick })
        let segProfile = CutsceneVideoEncodingProfile(
            dimensions: outDims,
            fps: segment.planned.timebase,
            codec: codec,
            keyframePolicy: .closedIDR(gopSize: mastering.gopSize, forcedIDRFrames: localIDRs)
        )
        try segProfile.validated()
        _ = try CutsceneSafeArtifactLayout.resolveContainedFile(named: segment.artifact.fileName, in: outDir)
        let tempName = ".tmp-mux-\(UUID().uuidString).mp4"
        let tempURL = outDir.appendingPathComponent(tempName)
        do throws(BasaltError) {
            try await encodeSegmentStreaming(
                segment: segment, mastering: mastering, tilePlan: tilePlan,
                profile: segProfile, tempURL: tempURL, clearCache: clearCache
            )
            try await CutsceneIDRVerifier.verify(tempURL, profile: segProfile, frameCount: segment.planned.emittedFrameCount)
            let digest = try CutsceneSceneManifestValidator.sha256RegularFile(
                at: tempURL, maxBytes: CutsceneSceneManifestValidator.defaultMaxSegmentBytes
            )
            let published = try CutsceneSafeArtifactLayout.publishStagedFile(
                tempName: tempName, to: segment.artifact.fileName, in: outDir
            )
            let metrics = CutsceneSegmentQualityMetrics(
                nativeMotionMAE: Double(segment.nativeMotionMAE),
                seamErrorL1: Double(segment.seamErrorL1),
                retryCount: segment.retryCount,
                finalSeed: segment.finalSeed,
                segmentSHA256: digest
            )
            let provenance = CutsceneSegmentProvenance(
                edge: segment.edge, tickRange: segment.planned.tickRange,
                idrFrames: segment.planned.idrFrames, metrics: metrics
            )
            return (published, provenance)
        } catch {
            withTaskCancellationShield { try? FileManager.default.removeItem(at: tempURL) }
            throw error
        }
    }
}

private extension CutscenePipelineOrchestrator {
    func encodeSegmentStreaming(
        segment: CutsceneAcceptedSegment,
        mastering: CutsceneMasteringSpec,
        tilePlan: TileGridPlan,
        profile: CutsceneVideoEncodingProfile,
        tempURL: URL,
        clearCache: Bool
    ) async throws(BasaltError) {
        let writer: AVAssetWriter
        do { writer = try AVAssetWriter(outputURL: tempURL, fileType: .mp4) }
        catch { throw .modelInferenceError(details: "cutscene muxer: \(error.localizedDescription)") }
        writer.shouldOptimizeForNetworkUse = true
        let videoInput = try AVAssetWriterMP4Muxer.makeCutsceneVideoInput(for: profile)
        guard writer.canAdd(videoInput) else {
            throw .modelInferenceError(details: "cutscene muxer: container rejected \(profile.codec.rawValue) track")
        }
        let attrs = CVPixelBufferCreationAttributes(
            pixelFormatType: CVPixelFormatType(rawValue: kCVPixelFormatType_32BGRA),
            size: CVImageSize(width: profile.width, height: profile.height)
        )
        let receiver = writer.inputPixelBufferReceiver(for: videoInput, pixelBufferAttributes: attrs)
        do {
            try writer.start()
            writer.startSession(atSourceTime: .zero)
            var previousDenoised: MLXArray?
            let denoiseStrength = Float(mastering.temporalDenoiseStrength)
            let grainStrength = Float(mastering.filmGrainStrength)
            for idx in 0 ..< segment.frames.dim(0) {
                try Self.checkCancellation()
                let params = FramePostParams(denoise: denoiseStrength, grain: grainStrength, seed: segment.finalSeed, frameIndex: idx)
                let buffer = try masterSingleFrameToBGRA(
                    rawFrame: segment.frames[idx], mastering: mastering, tilePlan: tilePlan,
                    previousDenoised: &previousDenoised, params: params
                )
                try await Self.appendBGRAFrame(
                    buffer, frameIndex: idx, fps: profile.fps, receiver: receiver, attrs: attrs
                )
                if clearCache, idx.isMultiple(of: 8) { Memory.clearCache() }
            }
            receiver.finish()
            await writer.finishWriting()
        } catch is CancellationError {
            withTaskCancellationShield { writer.cancelWriting() }
            throw .cancelled
        } catch let err as BasaltError {
            withTaskCancellationShield { writer.cancelWriting() }
            throw err
        } catch {
            withTaskCancellationShield { writer.cancelWriting() }
            throw .modelInferenceError(details: "cutscene muxer: \(error.localizedDescription)")
        }
        guard writer.status == .completed else {
            let reason = writer.error?.localizedDescription ?? "status \(writer.status.rawValue)"
            throw .modelInferenceError(details: "cutscene muxer failed: \(reason)")
        }
    }

    func masterSingleFrameToBGRA(
        rawFrame: MLXArray,
        mastering: CutsceneMasteringSpec,
        tilePlan: TileGridPlan,
        previousDenoised: inout MLXArray?,
        params: FramePostParams
    ) throws(BasaltError) -> AVVideoFrameBuffer {
        let upscaler = providers.tileUpscaler
        let upscaled = try CutsceneMasteringKernels.tiledUpscale(rawFrame, plan: tilePlan) { tile throws(BasaltError) in
            do {
                return try upscaler.upscaleTile(tile, scaleFactor: tilePlan.scaleFactor)
            } catch let error as BasaltError {
                throw error
            } catch {
                throw .modelInferenceError(details: "cutscene tiled upscale: \(error.localizedDescription)")
            }
        }
        let down = try CutsceneMasteringKernels.areaDownsample(
            upscaled, targetHeight: mastering.outputHeight, targetWidth: mastering.outputWidth
        )
        let denoised = try Self.streamDenoiseFrame(
            down.expandedDimensions(axis: 0),
            previousDenoised: &previousDenoised,
            strength: params.denoise
        )
        let finalFrame: MLXArray
        if params.grain > 0.0 {
            let grainSeed = Self.frameGrainSeed(baseSeed: params.seed, frameIndex: params.frameIndex)
            finalFrame = try CutsceneMasteringKernels.applyFilmGrain35mm(denoised, strength: params.grain, seed: grainSeed)
        } else {
            finalFrame = denoised
        }
        let clamped = MLX.clip(finalFrame[0].asType(.float32), min: Float(0), max: Float(1))
        eval(clamped)
        let rgb = clamped.asArray(Float.self)
        return try AVVideoFrameBuffer.fromRGBFloats(rgb.span, width: mastering.outputWidth, height: mastering.outputHeight)
    }

    static func appendBGRAFrame(
        _ frame: AVVideoFrameBuffer,
        frameIndex: Int,
        fps: Int,
        receiver: AVAssetWriterInput.PixelBufferReceiver,
        attrs: CVPixelBufferCreationAttributes
    ) async throws {
        var mutableBuf: CVMutablePixelBuffer
        if let pool = receiver.pixelBufferPool {
            mutableBuf = try pool.makeMutablePixelBuffer()
        } else {
            mutableBuf = try CVMutablePixelBuffer(attrs)
        }
        copyBGRAFrame(frame, into: &mutableBuf)
        let pts = CMTime(value: Int64(frameIndex), timescale: CMTimeScale(fps))
        try await receiver.append(CVReadOnlyPixelBuffer(mutableBuf), with: pts)
    }

    static func copyBGRAFrame(_ frame: AVVideoFrameBuffer, into buffer: inout CVMutablePixelBuffer) {
        let srcStride = frame.width * 4
        frame.bgraBytes.withUnsafeBytes { srcRaw in
            guard let srcBase = srcRaw.baseAddress else { return }
            buffer.accessUnsafeMutableRawPlaneBytes { planes in
                guard let plane = planes.first, let dstBase = plane.bytes.baseAddress else { return }
                let dstStride = plane.properties.bytesPerRow
                let copyWidth = min(srcStride, dstStride)
                for row in 0 ..< frame.height {
                    guard (row + 1) * dstStride <= plane.bytes.count else { break }
                    memcpy(dstBase.advanced(by: row * dstStride), srcBase.advanced(by: row * srcStride), copyWidth)
                }
            }
        }
    }
}

extension CutscenePipelineOrchestrator {
    static func remuxClosedSegments(
        segmentURLs: [URL],
        plan: CutsceneTimelinePlan,
        mastering: CutsceneMasteringSpec,
        fileName: String,
        in outDir: URL
    ) async throws(BasaltError) -> URL {
        guard !segmentURLs.isEmpty else {
            throw .invalidRequestStructure(details: "cutscene remux: no segment files to concatenate")
        }
        let codec: CutsceneCodec = mastering.codec == "hevc_videotoolbox" ? .hevc : .h264High
        let outDims = VideoDimensions(width: mastering.outputWidth, height: mastering.outputHeight)
        let combinedProfile = CutsceneVideoEncodingProfile(
            dimensions: outDims,
            fps: plan.timebase,
            codec: codec,
            keyframePolicy: .closedIDR(gopSize: mastering.gopSize, forcedIDRFrames: Set(plan.segments.flatMap(\.idrFrames)))
        )
        try combinedProfile.validated()
        _ = try CutsceneSafeArtifactLayout.resolveContainedFile(named: fileName, in: outDir)
        let formatHint = try await loadPrimaryVideoFormatDescription(from: segmentURLs[0])
        let tempName = ".tmp-remux-\(UUID().uuidString).mp4"
        let tempURL = outDir.appendingPathComponent(tempName)
        do throws(BasaltError) {
            try await writePassthroughConcat(
                segmentURLs: segmentURLs, formatHint: formatHint, timebase: plan.timebase, tempURL: tempURL
            )
            try await CutsceneIDRVerifier.verify(tempURL, profile: combinedProfile, frameCount: plan.totalFrames)
            return try CutsceneSafeArtifactLayout.publishStagedFile(tempName: tempName, to: fileName, in: outDir)
        } catch {
            withTaskCancellationShield { try? FileManager.default.removeItem(at: tempURL) }
            throw error
        }
    }

    private static func loadPrimaryVideoFormatDescription(from url: URL) async throws(BasaltError) -> CMFormatDescription {
        do {
            let asset = AVURLAsset(url: url)
            let tracks = try await asset.loadTracks(withMediaType: .video)
            guard let track = tracks.first, let format = try await track.load(.formatDescriptions).first else {
                throw BasaltError.modelInferenceError(details: "cutscene remux: missing video format description in '\(url.lastPathComponent)'")
            }
            return format
        } catch let err as BasaltError {
            throw err
        } catch {
            throw .modelInferenceError(details: "cutscene remux: failed to inspect '\(url.lastPathComponent)': \(error.localizedDescription)")
        }
    }

    private static func writePassthroughConcat(
        segmentURLs: [URL],
        formatHint: CMFormatDescription,
        timebase: Int,
        tempURL: URL
    ) async throws(BasaltError) {
        let writer: AVAssetWriter
        do { writer = try AVAssetWriter(outputURL: tempURL, fileType: .mp4) }
        catch { throw .modelInferenceError(details: "cutscene remux: cannot create AVAssetWriter: \(error.localizedDescription)") }
        writer.shouldOptimizeForNetworkUse = true
        let input = AVAssetWriterInput(mediaType: .video, outputSettings: nil, sourceFormatHint: formatHint)
        guard writer.canAdd(input) else {
            throw .modelInferenceError(details: "cutscene remux: container rejected passthrough video input")
        }
        let receiver = writer.inputReceiver(for: input)
        do {
            try writer.start()
            writer.startSession(atSourceTime: .zero)
            var frameCursor: Int64 = 0
            for url in segmentURLs {
                try await streamPassthroughSegment(at: url, receiver: receiver, timebase: timebase, frameCursor: &frameCursor)
            }
            receiver.finish()
            await writer.finishWriting()
        } catch is CancellationError {
            withTaskCancellationShield { writer.cancelWriting() }
            throw .cancelled
        } catch let err as BasaltError {
            withTaskCancellationShield { writer.cancelWriting() }
            throw err
        } catch {
            withTaskCancellationShield { writer.cancelWriting() }
            throw .modelInferenceError(details: "cutscene remux: \(error.localizedDescription)")
        }
        guard writer.status == .completed else {
            let reason = writer.error?.localizedDescription ?? "status \(writer.status.rawValue)"
            throw .modelInferenceError(details: "cutscene remux failed: \(reason)")
        }
    }
}

private extension CutscenePipelineOrchestrator {
    static func streamPassthroughSegment(
        at url: URL,
        receiver: AVAssetWriterInput.SampleBufferReceiver,
        timebase: Int,
        frameCursor: inout Int64
    ) async throws(BasaltError) {
        let asset = AVURLAsset(url: url)
        let videoTrack: AVAssetTrack
        do {
            guard let track = try await asset.loadTracks(withMediaType: .video).first else {
                throw BasaltError.modelInferenceError(details: "cutscene remux: missing video track in '\(url.lastPathComponent)'")
            }
            videoTrack = track
        } catch let err as BasaltError { throw err }
        catch { throw .modelInferenceError(details: "cutscene remux: track load failed: \(error.localizedDescription)") }
        let reader: AVAssetReader
        do { reader = try AVAssetReader(asset: asset) }
        catch { throw .modelInferenceError(details: "cutscene remux: reader init failed: \(error.localizedDescription)") }
        let output = AVAssetReaderTrackOutput(track: videoTrack, outputSettings: nil)
        guard reader.canAdd(output) else {
            throw .modelInferenceError(details: "cutscene remux: reader rejected passthrough track output")
        }
        let provider = reader.outputProvider(for: output)
        do {
            try reader.start()
            while let sample = try await provider.next() {
                try checkCancellation()
                guard let dataSample = CMReadySampleBuffer<CMReadOnlyDataBlockBuffer>(sample),
                      dataSample.presentationTimeStamp.isValid else {
                    continue
                }
                let retimed = try retimeSampleBuffer(dataSample, frameIndex: frameCursor, timebase: timebase)
                try await receiver.append(retimed)
                frameCursor += 1
            }
        } catch is CancellationError {
            reader.cancelReading()
            throw .cancelled
        } catch let err as BasaltError {
            reader.cancelReading()
            throw err
        } catch {
            reader.cancelReading()
            throw .modelInferenceError(details: "cutscene remux: \(error.localizedDescription)")
        }
        guard reader.status == .completed else {
            let reason = reader.error?.localizedDescription ?? "status \(reader.status.rawValue)"
            throw .modelInferenceError(details: "cutscene remux: reader failed for '\(url.lastPathComponent)': \(reason)")
        }
    }

    static func retimeSampleBuffer(
        _ sample: CMReadySampleBuffer<CMReadOnlyDataBlockBuffer>,
        frameIndex: Int64,
        timebase: Int
    ) throws(BasaltError) -> CMReadySampleBuffer<CMSampleBuffer.DynamicContent> {
        guard sample.sampleCount == 1, let scale = CMTimeScale(exactly: timebase), scale > 0 else {
            throw .modelInferenceError(details: "cutscene remux: invalid single-sample video timing")
        }
        var properties = sample.sampleProperties
        properties.timings = [CMSampleTimingInfo(
            duration: CMTime(value: 1, timescale: scale),
            presentationTimeStamp: CMTime(value: frameIndex, timescale: scale),
            decodeTimeStamp: .invalid
        )]
        let retimed = CMReadySampleBuffer(
            dataBuffer: sample.content,
            formatDescription: sample.formatDescription,
            sampleProperties: properties
        )
        return CMReadySampleBuffer<CMSampleBuffer.DynamicContent>(retimed)
    }
}

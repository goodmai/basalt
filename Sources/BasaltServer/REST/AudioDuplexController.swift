import Foundation
import Hummingbird
import HTTPTypes
import BasaltCore

struct AudioDuplexController: Sendable {
    static let duplexPath = "/v1/audio/duplex"
    static let modelsPath = "/v1/audio/duplex/models"
    static let bodyLimit = 8 * 1024 * 1024

    private static let modelHeader = HTTPField.Name("X-Basalt-Duplex-Model")!
    private static let sampleRateHeader = HTTPField.Name("X-Basalt-Duplex-Sample-Rate")!

    let provider: (any DuplexSpeechProvider)?
    var pipelines: PipelineRegistry? = nil

    func add(to group: RouterGroup<BasicRequestContext>) {
        group.post("/audio/duplex", use: duplex)
        group.get("/audio/duplex/models", use: models)
    }

    private func resolveProvider() async -> (any DuplexSpeechProvider)? {
        if let live = await pipelines?.system(ComposeSpec.defaultPipeline)?.duplexSpeech {
            return live
        }
        return provider
    }

    @Sendable
    func models(request: Request, context: BasicRequestContext) async throws -> Response {
        let active = await resolveProvider()
        let items: [DuplexSpeechModelInfo] = if let active { [await active.info] } else { [] }
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        var buffer = ByteBuffer()
        buffer.writeBytes(try encoder.encode(ModelsEnvelope(models: items)))
        return Response(status: .ok, headers: [.contentType: "application/json"], body: ResponseBody(byteBuffer: buffer))
    }

    @Sendable
    func duplex(request: Request, context: BasicRequestContext) async throws -> Response {
        let body: ByteBuffer
        do {
            body = try await request.body.collect(upTo: Self.bodyLimit)
        } catch let error as any HTTPResponseError where error.status == .contentTooLarge {
            return ProviderErrorResponse.response(
                status: .contentTooLarge,
                message: "a duplex audio request is limited to \(Self.bodyLimit >> 20) MB",
                shape: .openAI
            )
        }
        do {
            let parsed = try Self.parseRequest(Data(body.readableBytesView))
            guard let active = await resolveProvider() else {
                throw BasaltError.invalidRequestStructure(details: "duplex: no full-duplex speech model is configured on this server")
            }
            let info = await active.info
            let session = try await active.startSession()
            let frameStream = Self.makeInputStream(parsed: parsed, targetRate: info.sampleRate, frameSamples: info.frameSamples)
            return try await Self.makeResponse(parsed: parsed, info: info, session: session, inputStream: frameStream)
        } catch {
            return ProviderErrorResponse.response(for: error, path: Self.duplexPath)
        }
    }

    static func parseRequest(_ data: Data) throws(BasaltError) -> ParsedDuplexRequest {
        let wire: WireDuplexRequest
        do {
            wire = try JSONDecoder().decode(WireDuplexRequest.self, from: data)
        } catch {
            throw .invalidRequestStructure(details: "duplex: body must be valid JSON matching /v1/audio/duplex")
        }
        return try wire.toParsed()
    }
}

extension AudioDuplexController {
    enum StreamMode: String, Sendable {
        case sse
        case audio
        case json
    }

    struct ModelsEnvelope: Encodable, Sendable {
        let models: [DuplexSpeechModelInfo]
    }

    struct WireDuplexRequest: Decodable {
        var model: String?
        var audio: String?
        var format: String?
        var sampleRate: Int?
        var streamFormat: String?
        var vadOverride: Float?
        var eotOverride: Float?

        enum CodingKeys: String, CodingKey {
            case model, audio, format
            case sampleRate = "sample_rate"
            case streamFormat = "stream_format"
            case vadOverride = "vad_override"
            case eotOverride = "eot_override"
        }

        func toParsed() throws(BasaltError) -> ParsedDuplexRequest {
            guard let audio, !audio.isEmpty, let rawBytes = Data(base64Encoded: audio), !rawBytes.isEmpty else {
                throw .invalidRequestStructure(details: "duplex: audio must be non-empty base64 WAV or PCM16LE")
            }
            let fmt = (format ?? "wav").lowercased()
            let decodedSamples: [Float]
            let decodedRate: Int
            if fmt == "wav" {
                let wav = try WAVEncoder.decode(rawBytes)
                decodedSamples = wav.samples
                decodedRate = wav.sampleRate
            } else if fmt == "pcm" || fmt == "pcm_24k" {
                let rate = fmt == "pcm_24k" ? SpeechRequest.defaultSampleRate : (sampleRate ?? SpeechRequest.defaultSampleRate)
                let chunk = try AudioChunk.decodePCM16LE(rawBytes, sampleRate: rate)
                decodedSamples = chunk.samples
                decodedRate = chunk.sampleRate
            } else {
                throw .invalidRequestStructure(details: "duplex: format must be wav, pcm, or pcm_24k")
            }
            let modeStr = (streamFormat ?? "sse").lowercased()
            guard let mode = StreamMode(rawValue: modeStr) else {
                throw .invalidRequestStructure(details: "duplex: stream_format must be sse, audio, or json")
            }
            return ParsedDuplexRequest(
                samples: decodedSamples,
                sampleRate: decodedRate,
                audioFormat: fmt,
                streamMode: mode,
                vadOverride: vadOverride,
                eotOverride: eotOverride
            )
        }
    }

    struct ParsedDuplexRequest: Sendable {
        let samples: [Float]
        let sampleRate: Int
        let audioFormat: String
        let streamMode: StreamMode
        let vadOverride: Float?
        let eotOverride: Float?
    }

    struct DuplexDeltaEvent: Encodable, Sendable {
        let type = "duplex.delta"
        let frameIndex: Int
        let textToken: Int32?
        let textPiece: String?
        let userCodes: [Int32]
        let agentCodes: [Int32]
        let audio: String
        let sampleRate: Int
        let latencyMs: Double

        enum CodingKeys: String, CodingKey {
            case type, audio
            case frameIndex = "frame_index"
            case textToken = "text_token"
            case textPiece = "text_piece"
            case userCodes = "user_codes"
            case agentCodes = "agent_codes"
            case sampleRate = "sample_rate"
            case latencyMs = "latency_ms"
        }
    }

    struct DuplexDoneEvent: Encodable, Sendable {
        let type = "duplex.done"
        let model: String
        let totalFrames: Int
        let sampleRate: Int
        let durationSeconds: Double
        let meanFrameMs: Double
        let transcript: String

        enum CodingKeys: String, CodingKey {
            case type, model, transcript
            case totalFrames = "total_frames"
            case sampleRate = "sample_rate"
            case durationSeconds = "duration_seconds"
            case meanFrameMs = "mean_frame_ms"
        }
    }

    struct DuplexJSONResponse: Encodable, Sendable {
        let model: String
        let totalFrames: Int
        let sampleRate: Int
        let durationSeconds: Double
        let meanFrameMs: Double
        let transcript: String
        let audioBase64: String

        enum CodingKeys: String, CodingKey {
            case model, transcript
            case totalFrames = "total_frames"
            case sampleRate = "sample_rate"
            case durationSeconds = "duration_seconds"
            case meanFrameMs = "mean_frame_ms"
            case audioBase64 = "audio_base64"
        }
    }
}

extension AudioDuplexController {
    private static func makeInputStream(
        parsed: ParsedDuplexRequest,
        targetRate: Int,
        frameSamples: Int
    ) -> AsyncThrowingStream<DuplexFrameInput, any Error> {
        let normalized = parsed.sampleRate != targetRate && !parsed.samples.isEmpty
            ? AudioChunk(samples: parsed.samples, sampleRate: parsed.sampleRate).resampled(to: targetRate).samples
            : parsed.samples
        let chunkLen = max(1, frameSamples)
        return AsyncThrowingStream { continuation in
            var offset = 0
            if normalized.isEmpty {
                continuation.yield(DuplexFrameInput(
                    pcmSamples: Array(repeating: 0, count: chunkLen),
                    sampleRate: targetRate,
                    vadOverride: parsed.vadOverride,
                    eotOverride: parsed.eotOverride
                ))
            } else {
                while offset < normalized.count {
                    let end = min(normalized.count, offset + chunkLen)
                    var slice = Array(normalized[offset ..< end])
                    if slice.count < chunkLen {
                        slice.append(contentsOf: repeatElement(Float(0), count: chunkLen - slice.count))
                    }
                    continuation.yield(DuplexFrameInput(
                        pcmSamples: slice,
                        sampleRate: targetRate,
                        vadOverride: parsed.vadOverride,
                        eotOverride: parsed.eotOverride
                    ))
                    offset = end
                }
            }
            continuation.finish()
        }
    }

    private static func makeResponse(
        parsed: ParsedDuplexRequest,
        info: DuplexSpeechModelInfo,
        session: any DuplexSpeechSession,
        inputStream: AsyncThrowingStream<DuplexFrameInput, any Error>
    ) async throws -> Response {
        switch parsed.streamMode {
        case .sse:
            return sseResponse(info: info, session: session, inputStream: inputStream)
        case .audio:
            return try await audioResponse(parsed: parsed, info: info, session: session, inputStream: inputStream)
        case .json:
            return try await jsonResponse(info: info, session: session, inputStream: inputStream)
        }
    }

    private static func sseResponse(
        info: DuplexSpeechModelInfo,
        session: any DuplexSpeechSession,
        inputStream: AsyncThrowingStream<DuplexFrameInput, any Error>
    ) -> Response {
        let headers: HTTPFields = [.contentType: "text/event-stream", .cacheControl: "no-cache", .connection: "keep-alive"]
        return SSEStream.response(headers: headers) { continuation in
            await streamSSE(info: info, session: session, inputStream: inputStream, continuation: continuation)
        }
    }

    private static func streamSSE(
        info: DuplexSpeechModelInfo,
        session: any DuplexSpeechSession,
        inputStream: AsyncThrowingStream<DuplexFrameInput, any Error>,
        continuation: AsyncStream<ByteBuffer>.Continuation
    ) async {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        var frameCount = 0
        var totalSamples = 0
        var totalLatencyMs = 0.0
        var transcript = ""
        let outputStream = await session.stream(inputStream)
        do {
            for try await step in outputStream {
                guard !Task.isCancelled else { return }
                frameCount += 1
                totalSamples += step.pcmSamples.count
                totalLatencyMs += step.frameLatencyMs
                if let piece = step.textPiece { transcript += piece }
                let b64 = AudioChunk(samples: step.pcmSamples, sampleRate: step.sampleRate).encodePCM16LE().base64EncodedString()
                let delta = DuplexDeltaEvent(
                    frameIndex: step.frameIndex,
                    textToken: step.textToken,
                    textPiece: step.textPiece,
                    userCodes: step.userAudioCodes,
                    agentCodes: step.agentAudioCodes,
                    audio: b64,
                    sampleRate: step.sampleRate,
                    latencyMs: step.frameLatencyMs
                )
                if let json = try? encoder.encode(delta),
                   !SSEStream.yieldEvent("duplex.delta", data: String(decoding: json, as: UTF8.self), to: continuation) {
                    return
                }
            }
            guard !Task.isCancelled else { return }
            let duration = Double(totalSamples) / Double(max(1, info.sampleRate))
            let done = DuplexDoneEvent(
                model: info.modelID,
                totalFrames: frameCount,
                sampleRate: info.sampleRate,
                durationSeconds: duration,
                meanFrameMs: frameCount > 0 ? totalLatencyMs / Double(frameCount) : 0,
                transcript: transcript
            )
            if let json = try? encoder.encode(done) {
                SSEStream.yieldEvent("duplex.done", data: String(decoding: json, as: UTF8.self), to: continuation)
            }
        } catch {
            guard !SSEStream.isCancellation(error) else { return }
            let message = ModelsController.publicMessage(for: error)
            if let json = try? JSONSerialization.data(withJSONObject: ["type": "error", "error": ["message": message]]) {
                SSEStream.yieldEvent("error", data: String(decoding: json, as: UTF8.self), to: continuation)
            }
        }
    }
}

extension AudioDuplexController {
    private static func collectOutput(
        info: DuplexSpeechModelInfo,
        session: any DuplexSpeechSession,
        inputStream: AsyncThrowingStream<DuplexFrameInput, any Error>
    ) async throws -> (samples: [Float], frames: Int, latencySum: Double, transcript: String) {
        var samples: [Float] = []
        var frames = 0
        var latencySum = 0.0
        var transcript = ""
        let outputStream = await session.stream(inputStream)
        for try await step in outputStream {
            frames += 1
            latencySum += step.frameLatencyMs
            samples.append(contentsOf: step.pcmSamples)
            if let piece = step.textPiece { transcript += piece }
        }
        return (samples, frames, latencySum, transcript)
    }

    private static func audioResponse(
        parsed: ParsedDuplexRequest,
        info: DuplexSpeechModelInfo,
        session: any DuplexSpeechSession,
        inputStream: AsyncThrowingStream<DuplexFrameInput, any Error>
    ) async throws -> Response {
        let collected = try await collectOutput(info: info, session: session, inputStream: inputStream)
        let bytes = parsed.audioFormat == "wav"
            ? WAVEncoder.encode(samples: collected.samples, sampleRate: info.sampleRate)
            : AudioChunk(samples: collected.samples, sampleRate: info.sampleRate).encodePCM16LE()
        let contentType = parsed.audioFormat == "wav" ? SpeechAudioFormat.wav.contentType : SpeechAudioFormat.pcm.contentType
        let headers: HTTPFields = [
            .contentType: contentType,
            modelHeader: info.modelID,
            sampleRateHeader: String(info.sampleRate),
        ]
        var buffer = ByteBuffer()
        buffer.writeBytes(bytes)
        return Response(status: .ok, headers: headers, body: ResponseBody(byteBuffer: buffer))
    }

    private static func jsonResponse(
        info: DuplexSpeechModelInfo,
        session: any DuplexSpeechSession,
        inputStream: AsyncThrowingStream<DuplexFrameInput, any Error>
    ) async throws -> Response {
        let collected = try await collectOutput(info: info, session: session, inputStream: inputStream)
        let wav = WAVEncoder.encode(samples: collected.samples, sampleRate: info.sampleRate)
        let payload = DuplexJSONResponse(
            model: info.modelID,
            totalFrames: collected.frames,
            sampleRate: info.sampleRate,
            durationSeconds: Double(collected.samples.count) / Double(max(1, info.sampleRate)),
            meanFrameMs: collected.frames > 0 ? collected.latencySum / Double(collected.frames) : 0,
            transcript: collected.transcript,
            audioBase64: wav.base64EncodedString()
        )
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        var buffer = ByteBuffer()
        buffer.writeBytes(try encoder.encode(payload))
        return Response(status: .ok, headers: [.contentType: "application/json"], body: ResponseBody(byteBuffer: buffer))
    }
}

import Foundation

public enum CutStormManifestBuilder: Sendable {
    public static let maxSegments = 4_000
    public static let maxWords = 40_000
    public static let maxWordsPerSegmentCap = 12
    public static let maxWordBytes = 128
    public static let maxTextBytes = 1_024
    public static let maxNameBytes = 200
    public static let maxIdentifierLength = 128
    public static let maxVolume = 2.0

    public static func buildManifest(
        _ request: CutStormManifestRequest,
        defaultPreset: String = CutStormConfig.defaultPreset
    ) throws(CutStormError) -> CutStormProjectManifest {
        let cleanName = sanitizeText(request.name, maxBytes: maxNameBytes)
        guard !cleanName.isEmpty else {
            throw .invalidRequest(reason: "project name must be non-empty")
        }
        let preset = try validateIdentifier(request.preset ?? defaultPreset, field: "preset")
        let language = try validateLanguage(request.language)
        let sourceVolume = try validateVolume(request.sourceVolume ?? 1.0, field: "source_volume")
        guard request.tracks.count == request.trackFileCount else {
            throw .invalidRequest(reason: "track metadata count must match uploaded track file count")
        }
        var validatedTracks: [CutStormAudioTrackSpec] = []
        validatedTracks.reserveCapacity(request.tracks.count)
        for track in request.tracks {
            let vol = try validateVolume(track.volume, field: "track.volume")
            validatedTracks.append(CutStormAudioTrackSpec(role: track.role, volume: vol))
        }
        let validatedSegments: [CutStormSegment]?
        if let segments = request.segments {
            validatedSegments = try validateSegments(segments)
        } else {
            validatedSegments = nil
        }
        return CutStormProjectManifest(
            name: cleanName,
            preset: preset,
            language: language,
            audio: CutStormAudioMix(subtitles: request.subtitles, sourceVolume: sourceVolume, tracks: validatedTracks),
            segments: validatedSegments
        )
    }

    public static func alignWordTimestamps(
        _ words: [WordTimestamp],
        maxWordsPerSegment: Int = 3,
        maxSegmentCount: Int = maxSegments
    ) throws(CutStormError) -> [CutStormSegment] {
        guard words.count <= maxWords else {
            throw .invalidRequest(reason: "word count exceeds limit \(maxWords)")
        }
        let chunkLimit = min(max(maxWordsPerSegment, 1), maxWordsPerSegmentCap)
        let segmentCap = min(max(maxSegmentCount, 1), maxSegments)
        var aligned: [CutStormWordTiming] = []
        var cursor = 0.0
        for item in words {
            let token = sanitizeText(item.word, maxBytes: maxWordBytes)
            guard !token.isEmpty else { continue }
            let rawStart = item.start.isFinite ? max(0, item.start) : cursor
            let start = max(cursor, rawStart)
            let rawEnd = item.end.isFinite ? max(start, item.end) : start
            aligned.append(CutStormWordTiming(start: start, end: rawEnd, text: token))
            cursor = rawEnd
        }
        return try groupWords(aligned, chunkSize: chunkLimit, maxSegmentCount: segmentCap)
    }

    public static func buildSegments(
        from transcription: Transcription,
        maxWordsPerSegment: Int = 3
    ) throws(CutStormError) -> [CutStormSegment] {
        if !transcription.words.isEmpty {
            return try alignWordTimestamps(transcription.words, maxWordsPerSegment: maxWordsPerSegment)
        }
        guard transcription.segments.count <= maxSegments else {
            throw .invalidRequest(reason: "segment count exceeds limit \(maxSegments)")
        }
        var output: [CutStormSegment] = []
        var cursor = 0.0
        for seg in transcription.segments {
            let cleaned = sanitizeText(seg.text, maxBytes: maxTextBytes)
            guard !cleaned.isEmpty else { continue }
            let start = max(cursor, seg.start.isFinite ? max(0, seg.start) : cursor)
            let end = max(start, seg.end.isFinite ? seg.end : start)
            let words = distributeWords(in: cleaned, start: start, end: end)
            output.append(CutStormSegment(start: start, end: end, text: cleaned, words: words))
            cursor = end
        }
        return output
    }

    public static func validateSegments(_ segments: [CutStormSegment]) throws(CutStormError) -> [CutStormSegment] {
        guard segments.count <= maxSegments else {
            throw .invalidRequest(reason: "segment count exceeds limit \(maxSegments)")
        }
        var output: [CutStormSegment] = []
        output.reserveCapacity(segments.count)
        var totalWords = 0
        var prevSegEnd = 0.0
        for segment in segments {
            let cleanedText = sanitizeText(segment.text, maxBytes: maxTextBytes)
            guard !cleanedText.isEmpty else {
                throw .invalidRequest(reason: "segment text must be non-empty")
            }
            guard segment.start.isFinite, segment.end.isFinite,
                  segment.start >= prevSegEnd, segment.end >= segment.start else {
                throw .invalidRequest(reason: "segment timestamps must be finite and monotonic")
            }
            totalWords += segment.words.count
            guard totalWords <= maxWords else {
                throw .invalidRequest(reason: "word count exceeds limit \(maxWords)")
            }
            let validatedWords = try validateWords(segment.words, segStart: segment.start, segEnd: segment.end)
            output.append(CutStormSegment(start: segment.start, end: segment.end, text: cleanedText, words: validatedWords))
            prevSegEnd = segment.end
        }
        return output
    }

    public static func validateIdentifier(_ raw: String, field: String) throws(CutStormError) -> String {
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty, trimmed.count <= maxIdentifierLength else {
            throw .invalidRequest(reason: "\(field) must be 1...\(maxIdentifierLength) characters")
        }
        guard !trimmed.contains("..") else {
            throw .invalidRequest(reason: "\(field) contains forbidden path sequence")
        }
        let valid = trimmed.unicodeScalars.allSatisfy { scalar in
            let v = scalar.value
            return (0x30 ... 0x39).contains(v)
                || (0x41 ... 0x5A).contains(v)
                || (0x61 ... 0x7A).contains(v)
                || scalar == "-" || scalar == "_"
        }
        guard valid else {
            throw .invalidRequest(reason: "\(field) contains disallowed characters")
        }
        return trimmed
    }

    public static func sanitizeText(_ raw: String, maxBytes: Int) -> String {
        var scalars = String.UnicodeScalarView()
        var pendingSpace = false
        for scalar in raw.unicodeScalars {
            let v = scalar.value
            if v < 0x20 || v == 0x7F {
                pendingSpace = !scalars.isEmpty
                continue
            }
            if scalar.properties.isWhitespace {
                pendingSpace = !scalars.isEmpty
                continue
            }
            if pendingSpace {
                scalars.append(" ")
                pendingSpace = false
            }
            scalars.append(scalar)
        }
        return truncateUTF8Safe(String(scalars), maxBytes: maxBytes)
    }

    public static func truncateUTF8Safe(_ text: String, maxBytes: Int) -> String {
        guard maxBytes > 0 else { return "" }
        if text.utf8.count <= maxBytes { return text }
        var out = ""
        var used = 0
        for character in text {
            let size = String(character).utf8.count
            if used + size > maxBytes { break }
            out.append(character)
            used += size
        }
        return out
    }
}

private extension CutStormManifestBuilder {
    static func validateLanguage(_ raw: String?) throws(CutStormError) -> String? {
        guard let raw else { return nil }
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return nil }
        guard trimmed.wholeMatch(of: /[A-Za-z]{2,3}(-[A-Za-z0-9]{2,4})?/) != nil else {
            throw .invalidRequest(reason: "language must be an ISO-639 code")
        }
        return trimmed.lowercased()
    }

    static func validateVolume(_ value: Double, field: String) throws(CutStormError) -> Double {
        guard value.isFinite, (0.0 ... maxVolume).contains(value) else {
            throw .invalidRequest(reason: "\(field) must be finite and in 0...\(maxVolume)")
        }
        return value
    }

    static func validateWords(
        _ words: [CutStormWordTiming],
        segStart: Double,
        segEnd: Double
    ) throws(CutStormError) -> [CutStormWordTiming] {
        var out: [CutStormWordTiming] = []
        out.reserveCapacity(words.count)
        var prevEnd = segStart
        for word in words {
            let cleaned = sanitizeText(word.text, maxBytes: maxWordBytes)
            guard !cleaned.isEmpty else {
                throw .invalidRequest(reason: "word text must be non-empty")
            }
            guard word.start.isFinite, word.end.isFinite,
                  word.start >= prevEnd, word.end >= word.start, word.end <= segEnd else {
                throw .invalidRequest(reason: "word timestamps must be finite, monotonic, and within segment bounds")
            }
            out.append(CutStormWordTiming(start: word.start, end: word.end, text: cleaned))
            prevEnd = word.end
        }
        return out
    }

    static func groupWords(
        _ words: [CutStormWordTiming],
        chunkSize: Int,
        maxSegmentCount: Int
    ) throws(CutStormError) -> [CutStormSegment] {
        guard !words.isEmpty else { return [] }
        var segments: [CutStormSegment] = []
        var index = 0
        while index < words.count {
            guard segments.count < maxSegmentCount else {
                throw .invalidRequest(reason: "caption segment count exceeds limit \(maxSegmentCount)")
            }
            let end = min(index + chunkSize, words.count)
            let chunk = Array(words[index ..< end])
            let text = sanitizeText(chunk.map(\.text).joined(separator: " "), maxBytes: maxTextBytes)
            let segStart = chunk[0].start
            let segEnd = chunk[chunk.count - 1].end
            segments.append(CutStormSegment(start: segStart, end: segEnd, text: text, words: chunk))
            index = end
        }
        return segments
    }

    static func distributeWords(in text: String, start: Double, end: Double) -> [CutStormWordTiming] {
        let tokens = text.split(whereSeparator: \.isWhitespace).map(String.init)
        guard !tokens.isEmpty else { return [] }
        let span = max(0, end - start)
        let step = span / Double(tokens.count)
        var out: [CutStormWordTiming] = []
        out.reserveCapacity(tokens.count)
        var cursor = start
        for (idx, token) in tokens.enumerated() {
            let wordEnd = idx == tokens.count - 1 ? end : max(cursor, start + step * Double(idx + 1))
            out.append(CutStormWordTiming(start: cursor, end: wordEnd, text: truncateUTF8Safe(token, maxBytes: maxWordBytes)))
            cursor = wordEnd
        }
        return out
    }
}

public enum CutStormResponseParser: Sendable {
    private struct PresetsEnvelope: Decodable {
        let presets: [CutStormPreset]
    }

    private struct PresetNamesEnvelope: Decodable {
        let presets: [String]
    }

    private struct RawProjectResponse: Decodable {
        let videoID: String
        let url: String

        enum CodingKeys: String, CodingKey {
            case videoID = "video_id"
            case url
        }
    }

    public static func parseHealth(_ data: Data, maxBytes: Int64 = CutStormConfig.defaultMaxControlBytes) throws(CutStormError) -> CutStormHealthResponse {
        try enforceSize(data, maxBytes: maxBytes)
        do {
            let decoded = try JSONDecoder().decode(CutStormHealthResponse.self, from: data)
            guard !decoded.status.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
                throw CutStormError.invalidResponse(reason: "health status is empty")
            }
            return decoded
        } catch let err as CutStormError {
            throw err
        } catch {
            throw .invalidResponse(reason: "malformed health JSON")
        }
    }

    public static func parsePresets(_ data: Data, maxBytes: Int64 = CutStormConfig.defaultMaxControlBytes) throws(CutStormError) -> [CutStormPreset] {
        try enforceSize(data, maxBytes: maxBytes)
        let decoder = JSONDecoder()
        if let list = try? decoder.decode([CutStormPreset].self, from: data) {
            return list
        }
        if let wrapped = try? decoder.decode(PresetsEnvelope.self, from: data) {
            return wrapped.presets
        }
        if let names = try? decoder.decode([String].self, from: data) {
            return names.map { CutStormPreset(id: $0, name: $0) }
        }
        if let wrappedNames = try? decoder.decode(PresetNamesEnvelope.self, from: data) {
            return wrappedNames.presets.map { CutStormPreset(id: $0, name: $0) }
        }
        throw .invalidResponse(reason: "malformed presets JSON")
    }

    public static func parseProjectCreated(
        _ data: Data,
        baseURL: URL,
        maxBytes: Int64 = CutStormConfig.defaultMaxControlBytes
    ) throws(CutStormError) -> CutStormProjectResult {
        try enforceSize(data, maxBytes: maxBytes)
        let raw: RawProjectResponse
        do {
            raw = try JSONDecoder().decode(RawProjectResponse.self, from: data)
        } catch {
            throw .invalidResponse(reason: "malformed project creation JSON")
        }
        let videoID = try CutStormManifestBuilder.validateIdentifier(raw.videoID, field: "video_id")
        let editor = try CutStormEndpointPolicy.projectEditorURL(baseURL: baseURL, videoID: videoID)
        let safeURL = raw.url.trimmingCharacters(in: .whitespacesAndNewlines)
        return CutStormProjectResult(
            videoID: videoID,
            url: safeURL.isEmpty ? editor.absoluteString : safeURL,
            editorURL: editor.absoluteString
        )
    }

    public static func parseExportResponse(
        _ data: Data,
        maxBytes: Int64 = CutStormConfig.defaultMaxControlBytes
    ) throws(CutStormError) -> CutStormExportResponse {
        try enforceSize(data, maxBytes: maxBytes)
        let decoded: CutStormExportResponse
        do {
            decoded = try JSONDecoder().decode(CutStormExportResponse.self, from: data)
        } catch {
            throw .invalidResponse(reason: "malformed export JSON")
        }
        let jobID = try CutStormManifestBuilder.validateIdentifier(decoded.jobID, field: "job_id")
        let videoID = try CutStormManifestBuilder.validateIdentifier(decoded.videoID, field: "video_id")
        return CutStormExportResponse(jobID: jobID, videoID: videoID, status: decoded.status)
    }

    public static func parseProgressEvent(
        _ data: Data,
        maxBytes: Int64 = 64 * 1024
    ) throws(CutStormError) -> CutStormProgressEvent {
        try enforceSize(data, maxBytes: maxBytes)
        let decoded: CutStormProgressEvent
        do {
            decoded = try JSONDecoder().decode(CutStormProgressEvent.self, from: data)
        } catch {
            throw .invalidResponse(reason: "malformed progress event JSON")
        }
        let phase = decoded.phase.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !phase.isEmpty, phase.count <= 64 else {
            throw .invalidResponse(reason: "progress phase is invalid")
        }
        guard decoded.percent.isFinite, (0.0 ... 100.0).contains(decoded.percent) else {
            throw .invalidResponse(reason: "progress percent must be in 0...100")
        }
        return CutStormProgressEvent(phase: phase, percent: decoded.percent)
    }

    private static func enforceSize(_ data: Data, maxBytes: Int64) throws(CutStormError) {
        guard Int64(data.count) <= maxBytes else {
            throw .responseTooLarge(maxBytes: maxBytes)
        }
    }
}

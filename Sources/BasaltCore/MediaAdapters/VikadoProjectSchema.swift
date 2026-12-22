import Foundation

public enum VikadoRenderPreset: String, Sendable, Codable, Equatable, CaseIterable {
    case landscape16x9
    case reel9x16
    case square1x1

    public var dimensions: (width: Int, height: Int) {
        switch self {
        case .landscape16x9: (1920, 1080)
        case .reel9x16: (1080, 1920)
        case .square1x1: (1080, 1080)
        }
    }
}

public enum VikadoRenderQuality: String, Sendable, Codable, Equatable, CaseIterable {
    case draft
    case standard
    case high
    case lossless
}

public enum VikadoAssetKind: String, Sendable, Codable, Equatable {
    case video
    case image
    case audio
}

public struct VikadoAssetRef: Sendable, Codable, Equatable {
    public let id: String
    public let kind: VikadoAssetKind
    public let filename: String
    public let sha256Hex: String
    public let byteCount: Int64
    public let durationSeconds: Double
    public private(set) var hasAudio: Bool?

    public init(
        id: String,
        kind: VikadoAssetKind,
        filename: String,
        sha256Hex: String,
        byteCount: Int64,
        durationSeconds: Double
    ) {
        self.id = id
        self.kind = kind
        self.filename = filename
        self.sha256Hex = sha256Hex
        self.byteCount = byteCount
        self.durationSeconds = durationSeconds
        self.hasAudio = nil
    }

    public func withAudio(_ hasAudio: Bool) -> VikadoAssetRef {
        var copy = self
        copy.hasAudio = hasAudio
        return copy
    }
}

public enum VikadoTrackKind: String, Sendable, Codable, Equatable {
    case video
    case audio
    case overlay
    case text
}

public struct VikadoClipTiming: Sendable, Codable, Equatable {
    public let startSeconds: Double
    public let durationSeconds: Double
    public let trimStartSeconds: Double

    public init(startSeconds: Double, durationSeconds: Double, trimStartSeconds: Double = 0) {
        self.startSeconds = startSeconds
        self.durationSeconds = durationSeconds
        self.trimStartSeconds = trimStartSeconds
    }
}

public struct VikadoClip: Sendable, Codable, Equatable {
    public let id: String
    public let assetID: String
    public let startSeconds: Double
    public let durationSeconds: Double
    public let trimStartSeconds: Double
    public let volume: Double
    public let opacity: Double

    public init(
        id: String,
        assetID: String,
        timing: VikadoClipTiming,
        volume: Double = 1.0,
        opacity: Double = 1.0
    ) {
        self.id = id
        self.assetID = assetID
        self.startSeconds = timing.startSeconds
        self.durationSeconds = timing.durationSeconds
        self.trimStartSeconds = timing.trimStartSeconds
        self.volume = volume
        self.opacity = opacity
    }
}

public struct VikadoTrack: Sendable, Codable, Equatable {
    public let id: String
    public let kind: VikadoTrackKind
    public let clips: [VikadoClip]
    public let muted: Bool

    public init(id: String, kind: VikadoTrackKind, clips: [VikadoClip], muted: Bool = false) {
        self.id = id
        self.kind = kind
        self.clips = clips
        self.muted = muted
    }
}

public struct VikadoSubtitleCue: Sendable, Codable, Equatable {
    public let index: Int
    public let startSeconds: Double
    public let endSeconds: Double
    public let text: String

    public init(index: Int, startSeconds: Double, endSeconds: Double, text: String) {
        self.index = index
        self.startSeconds = startSeconds
        self.endSeconds = endSeconds
        self.text = text
    }
}

public struct VikadoOutputEncoding: Sendable, Codable, Equatable {
    public let format: String
    public let codec: String
    public let includeAudio: Bool

    public init(format: String = "mp4", codec: String = "h264", includeAudio: Bool = true) {
        self.format = format
        self.codec = codec
        self.includeAudio = includeAudio
    }
}

public struct VikadoRenderOptions: Sendable, Codable, Equatable {
    public let quality: VikadoRenderQuality
    public let fps: Int
    public let width: Int
    public let height: Int
    public let format: String
    public let codec: String
    public let includeAudio: Bool

    public init(
        quality: VikadoRenderQuality = .standard,
        fps: Int = 30,
        width: Int = 1920,
        height: Int = 1080,
        encoding: VikadoOutputEncoding = .init()
    ) {
        self.quality = quality
        self.fps = fps
        self.width = width
        self.height = height
        self.format = encoding.format
        self.codec = encoding.codec
        self.includeAudio = encoding.includeAudio
    }
}

public struct VikadoDocumentOptions: Sendable, Equatable {
    public let schemaVersion: Int
    public let fps: Int
    public let subtitles: [VikadoSubtitleCue]
    public let renderOptions: VikadoRenderOptions?

    public init(
        schemaVersion: Int = VikadoCompatibilityPolicy.current.pinnedProjectSchemaVersion,
        fps: Int = 30,
        subtitles: [VikadoSubtitleCue] = [],
        renderOptions: VikadoRenderOptions? = nil
    ) {
        self.schemaVersion = schemaVersion
        self.fps = fps
        self.subtitles = subtitles
        self.renderOptions = renderOptions
    }
}

public struct VikadoProjectDocument: Sendable, Codable, Equatable {
    public let schemaVersion: Int
    public let id: String
    public let name: String
    public let width: Int
    public let height: Int
    public let fps: Int
    public let preset: VikadoRenderPreset
    public let backdropBlurFill: Bool
    public let silenceCutMetadata: Bool
    public let assets: [VikadoAssetRef]
    public let tracks: [VikadoTrack]
    public let subtitles: [VikadoSubtitleCue]
    public let renderOptions: VikadoRenderOptions

    public init(
        id: String,
        name: String,
        preset: VikadoRenderPreset = .landscape16x9,
        assets: [VikadoAssetRef],
        tracks: [VikadoTrack],
        options: VikadoDocumentOptions = .init()
    ) {
        let dims = preset.dimensions
        self.schemaVersion = options.schemaVersion
        self.id = id
        self.name = name
        self.width = dims.width
        self.height = dims.height
        self.fps = options.fps
        self.preset = preset
        self.backdropBlurFill = (preset == .reel9x16)
        self.silenceCutMetadata = (preset == .reel9x16)
        self.assets = assets
        self.tracks = tracks
        self.subtitles = options.subtitles
        self.renderOptions = options.renderOptions ?? VikadoRenderOptions(
            fps: options.fps,
            width: dims.width,
            height: dims.height
        )
    }

    public func exportLocalProjectJSON() throws(VikadoError) -> Data {
        try VikadoProjectBuilder.exportLocalProjectJSON(self)
    }
}

public enum VikadoProjectBuilder: Sendable {
    public static func buildProject(
        id: String,
        name: String,
        preset: VikadoRenderPreset = .landscape16x9,
        quality: VikadoRenderQuality = .standard,
        assets: [VikadoAssetRef],
        srtContent: String? = nil
    ) throws(VikadoError) -> VikadoProjectDocument {
        let trimmedID = id.trimmingCharacters(in: .whitespacesAndNewlines)
        let trimmedName = name.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmedID.isEmpty, !trimmedName.isEmpty else {
            throw .invalidRequest(reason: "project id and name must be non-empty")
        }
        guard !assets.isEmpty else {
            throw .invalidRequest(reason: "at least one media asset is required")
        }
        guard quality != .lossless else {
            throw .invalidRequest(reason: "Vikado render quality 'lossless' is not supported by upstream Vikado v1")
        }
        let assembled = try assembleTracks(from: assets)
        let dims = preset.dimensions
        let options = VikadoRenderOptions(
            quality: quality,
            fps: 30,
            width: dims.width,
            height: dims.height,
            encoding: VikadoOutputEncoding(includeAudio: assembled.hasAudio)
        )
        let docOptions = VikadoDocumentOptions(
            schemaVersion: VikadoCompatibilityPolicy.current.pinnedProjectSchemaVersion,
            fps: 30,
            subtitles: srtContent.map(parseSRT) ?? [],
            renderOptions: options
        )
        return VikadoProjectDocument(
            id: trimmedID,
            name: trimmedName,
            preset: preset,
            assets: assembled.uniqueAssets,
            tracks: assembled.tracks,
            options: docOptions
        )
    }

    public static func exportLocalProjectJSON(_ document: VikadoProjectDocument) throws(VikadoError) -> Data {
        guard document.schemaVersion == VikadoCompatibilityPolicy.current.pinnedProjectSchemaVersion else {
            throw .projectSchemaDrift(
                serverSchemaVersion: document.schemaVersion,
                pinnedSchemaVersion: VikadoCompatibilityPolicy.current.pinnedProjectSchemaVersion
            )
        }
        guard document.renderOptions.quality != .lossless else {
            throw .invalidRequest(reason: "Vikado render quality 'lossless' is not supported by upstream Vikado v1")
        }
        let upstream = UpstreamProject(document: document)
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys, .withoutEscapingSlashes]
        encoder.nonConformingFloatEncodingStrategy = .throw
        do {
            return try encoder.encode(upstream)
        } catch {
            throw .invalidRequest(reason: "failed to encode Vikado project JSON: \(error.localizedDescription)")
        }
    }

    public static func isValidSHA256Hex(_ value: String) -> Bool {
        guard value.utf8.count == 64 else { return false }
        return value.unicodeScalars.allSatisfy {
            ("0" ... "9").contains($0) || ("a" ... "f").contains($0) || ("A" ... "F").contains($0)
        }
    }

    public static func parseSRT(_ raw: String) -> [VikadoSubtitleCue] {
        let normalized = raw.replacingOccurrences(of: "\r\n", with: "\n")
        let blocks = normalized.components(separatedBy: "\n\n")
        var cues: [VikadoSubtitleCue] = []
        for block in blocks {
            let lines = block.split(separator: "\n", omittingEmptySubsequences: false).map(String.init)
            guard lines.count >= 3,
                  let idx = Int(lines[0].trimmingCharacters(in: .whitespaces)),
                  let range = lines[1].range(of: "-->") else { continue }
            let startText = String(lines[1][..<range.lowerBound]).trimmingCharacters(in: .whitespaces)
            let endText = String(lines[1][range.upperBound...]).trimmingCharacters(in: .whitespaces)
            guard let start = parseSRTTimestamp(startText), let end = parseSRTTimestamp(endText), end > start else {
                continue
            }
            let text = lines.dropFirst(2).joined(separator: "\n").trimmingCharacters(in: .whitespacesAndNewlines)
            if !text.isEmpty {
                cues.append(VikadoSubtitleCue(index: idx, startSeconds: start, endSeconds: end, text: text))
            }
        }
        return cues
    }

    private static func assembleTracks(
        from assets: [VikadoAssetRef]
    ) throws(VikadoError) -> (uniqueAssets: [VikadoAssetRef], tracks: [VikadoTrack], hasAudio: Bool) {
        var seenHashes: [String: VikadoAssetRef] = [:]
        var uniqueAssets: [VikadoAssetRef] = []
        var videoClips: [VikadoClip] = []
        var audioClips: [VikadoClip] = []
        var videoCursor = 0.0
        var audioCursor = 0.0
        for asset in assets {
            guard isValidSHA256Hex(asset.sha256Hex), asset.byteCount > 0,
                  asset.durationSeconds.isFinite, asset.durationSeconds > 0 else {
                throw .invalidRequest(reason: "asset '\(asset.id)' has invalid hash, byte count, or duration")
            }
            let canonical = seenHashes[asset.sha256Hex] ?? asset
            if seenHashes[asset.sha256Hex] == nil {
                seenHashes[asset.sha256Hex] = asset
                uniqueAssets.append(asset)
            }
            if asset.kind == .audio {
                let timing = VikadoClipTiming(startSeconds: audioCursor, durationSeconds: asset.durationSeconds)
                audioClips.append(VikadoClip(id: "clip-a-\(audioClips.count)", assetID: canonical.id, timing: timing))
                audioCursor += asset.durationSeconds
            } else {
                let timing = VikadoClipTiming(startSeconds: videoCursor, durationSeconds: asset.durationSeconds)
                videoClips.append(VikadoClip(id: "clip-v-\(videoClips.count)", assetID: canonical.id, timing: timing))
                videoCursor += asset.durationSeconds
            }
        }
        var tracks: [VikadoTrack] = []
        if !videoClips.isEmpty { tracks.append(VikadoTrack(id: "track-video-0", kind: .video, clips: videoClips)) }
        if !audioClips.isEmpty { tracks.append(VikadoTrack(id: "track-audio-0", kind: .audio, clips: audioClips)) }
        let hasAnyAudio = !audioClips.isEmpty || uniqueAssets.contains { $0.kind == .video && $0.hasAudio == true }
        return (uniqueAssets, tracks, hasAnyAudio)
    }

    private static func parseSRTTimestamp(_ raw: String) -> Double? {
        let clean = raw.replacingOccurrences(of: ",", with: ".")
        let parts = clean.split(separator: ":")
        guard parts.count == 3,
              let h = Double(parts[0]),
              let m = Double(parts[1]),
              let s = Double(parts[2]),
              h >= 0, m >= 0, s >= 0 else { return nil }
        return h * 3600 + m * 60 + s
    }
}

public extension VikadoProjectBuilder {
    static func encodeUpstreamRenderEnvelope(_ document: VikadoProjectDocument) throws(VikadoError) -> Data {
        guard document.schemaVersion == VikadoCompatibilityPolicy.current.pinnedProjectSchemaVersion else {
            throw .projectSchemaDrift(
                serverSchemaVersion: document.schemaVersion,
                pinnedSchemaVersion: VikadoCompatibilityPolicy.current.pinnedProjectSchemaVersion
            )
        }
        let envelope = try UpstreamRenderEnvelope(document: document)
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys, .withoutEscapingSlashes]
        encoder.nonConformingFloatEncodingStrategy = .throw
        do {
            return try encoder.encode(envelope)
        } catch {
            throw .invalidRequest(reason: "failed to encode upstream Vikado render envelope: \(error.localizedDescription)")
        }
    }
}

private struct UpstreamRenderEnvelope: Encodable {
    let project: UpstreamProject
    let options: UpstreamRenderOptions

    init(document: VikadoProjectDocument) throws(VikadoError) {
        let quality: String
        switch document.renderOptions.quality {
        case .draft: quality = "draft"
        case .standard: quality = "standard"
        case .high: quality = "high"
        case .lossless:
            throw .invalidRequest(reason: "Vikado render quality 'lossless' is not supported by upstream Vikado v1")
        }
        self.project = UpstreamProject(document: document)
        self.options = UpstreamRenderOptions(quality: quality, scale: 1.0)
    }
}

private struct UpstreamRenderOptions: Encodable {
    let quality: String
    let scale: Double
}

private struct UpstreamProject: Encodable {
    let schemaVersion: Int
    let id: String
    let name: String
    let fps: Double
    let width: Int
    let height: Int
    let canvasBackground: String
    let tracks: [UpstreamTrack]
    let assets: [UpstreamAsset]
    let subtitles: UpstreamSubtitleTrack?
    let createdAt: String
    let updatedAt: String

    init(document: VikadoProjectDocument) {
        self.schemaVersion = document.schemaVersion
        self.id = document.id
        self.name = document.name
        self.fps = Double(document.fps)
        self.width = document.width
        self.height = document.height
        self.canvasBackground = "#000000"
        self.assets = document.assets.map { UpstreamAsset(ref: $0, width: document.width, height: document.height, fps: document.fps) }
        let assetKinds = Dictionary(document.assets.map { ($0.id, $0.kind) }, uniquingKeysWith: { first, _ in first })
        self.tracks = document.tracks.map { UpstreamTrack(track: $0, assetKinds: assetKinds) }
        self.subtitles = document.subtitles.isEmpty ? nil : UpstreamSubtitleTrack(cues: document.subtitles)
        self.createdAt = "1970-01-01T00:00:00.000Z"
        self.updatedAt = "1970-01-01T00:00:00.000Z"
    }

    enum CodingKeys: String, CodingKey {
        case schemaVersion, id, name, fps, width, height, canvasBackground, tracks, assets, subtitles, createdAt, updatedAt
    }

    func encode(to encoder: any Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        try c.encode(schemaVersion, forKey: .schemaVersion); try c.encode(id, forKey: .id); try c.encode(name, forKey: .name)
        try c.encode(fps, forKey: .fps); try c.encode(width, forKey: .width); try c.encode(height, forKey: .height)
        try c.encode(canvasBackground, forKey: .canvasBackground); try c.encode(tracks, forKey: .tracks); try c.encode(assets, forKey: .assets)
        if let subtitles { try c.encode(subtitles, forKey: .subtitles) } else { try c.encodeNil(forKey: .subtitles) }
        try c.encode(createdAt, forKey: .createdAt); try c.encode(updatedAt, forKey: .updatedAt)
    }
}

private struct UpstreamAsset: Encodable {
    let id: String; let kind: String; let name: String; let hash: String
    let duration: Double?; let width: Double?; let height: Double?; let fps: Double?
    let hasAudio: Bool; let mimeType: String

    init(ref: VikadoAssetRef, width: Int, height: Int, fps: Int) {
        self.id = ref.id; self.kind = ref.kind.rawValue; self.name = ref.filename; self.hash = ref.sha256Hex.lowercased()
        self.duration = ref.kind == .image ? nil : ref.durationSeconds
        self.width = ref.kind == .audio ? nil : Double(width)
        self.height = ref.kind == .audio ? nil : Double(height)
        self.fps = ref.kind == .video ? Double(fps) : nil
        self.hasAudio = ref.kind == .audio ? true : (ref.kind == .video && (ref.hasAudio ?? false))
        self.mimeType = switch ref.kind { case .video: "video/mp4"; case .audio: "audio/mpeg"; case .image: "image/png" }
    }
}

private struct UpstreamTrack: Encodable {
    let id: String; let kind: String; let name: String; let muted: Bool; let hidden: Bool; let clips: [UpstreamClip]

    init(track: VikadoTrack, assetKinds: [String: VikadoAssetKind]) {
        self.id = track.id; self.kind = track.kind == .audio ? "audio" : (track.kind == .text ? "text" : "video")
        self.name = track.id; self.muted = track.muted; self.hidden = false
        self.clips = track.clips.map { UpstreamClip(clip: $0, trackKind: track.kind, assetKind: assetKinds[$0.assetID]) }
    }
}

private struct UpstreamTransform: Encodable { let x: Double; let y: Double; let scale: Double; let rotation: Double; let opacity: Double }
private struct UpstreamAdjustments: Encodable { let brightness: Double; let contrast: Double; let saturation: Double; let temperature: Double }

private struct UpstreamClip: Encodable {
    let type: String; let id: String; let start: Double; let duration: Double; let assetId: String
    let sourceIn: Double; let speed: Double; let volume: Double; let muted: Bool
    let transform: UpstreamTransform?; let adjustments: UpstreamAdjustments?; let fadeIn: Double; let fadeOut: Double

    init(clip: VikadoClip, trackKind: VikadoTrackKind, assetKind: VikadoAssetKind?) {
        let isAudio = trackKind == .audio || assetKind == .audio
        let isImage = !isAudio && assetKind == .image
        self.type = isAudio ? "audio" : (isImage ? "image" : "video")
        self.id = clip.id; self.start = clip.startSeconds; self.duration = clip.durationSeconds; self.assetId = clip.assetID
        self.sourceIn = clip.trimStartSeconds; self.speed = 1.0; self.volume = clip.volume; self.muted = false
        self.transform = isAudio ? nil : UpstreamTransform(x: 0, y: 0, scale: 1, rotation: 0, opacity: clip.opacity)
        self.adjustments = isAudio ? nil : UpstreamAdjustments(brightness: 0, contrast: 0, saturation: 0, temperature: 0)
        self.fadeIn = 0; self.fadeOut = 0
    }

    enum CodingKeys: String, CodingKey {
        case type, id, start, duration, assetId, sourceIn, speed, volume, muted, transform, adjustments, filter, fadeIn, fadeOut, transitionOut
    }

    func encode(to encoder: any Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        try c.encode(type, forKey: .type); try c.encode(id, forKey: .id); try c.encode(start, forKey: .start)
        try c.encode(duration, forKey: .duration); try c.encode(assetId, forKey: .assetId)
        try c.encode(volume, forKey: .volume); try c.encode(fadeIn, forKey: .fadeIn); try c.encode(fadeOut, forKey: .fadeOut)
        if type == "video" {
            try c.encode(sourceIn, forKey: .sourceIn); try c.encode(speed, forKey: .speed); try c.encode(muted, forKey: .muted)
            try c.encodeIfPresent(transform, forKey: .transform); try c.encodeIfPresent(adjustments, forKey: .adjustments)
            try c.encodeNil(forKey: .filter); try c.encodeNil(forKey: .transitionOut)
        } else if type == "image" {
            try c.encodeIfPresent(transform, forKey: .transform); try c.encodeIfPresent(adjustments, forKey: .adjustments)
            try c.encodeNil(forKey: .filter); try c.encodeNil(forKey: .transitionOut)
        } else {
            try c.encode(sourceIn, forKey: .sourceIn); try c.encode(speed, forKey: .speed)
        }
    }
}

private struct UpstreamSubtitleTrack: Encodable {
    let id: String; let style: UpstreamTextStyle; let cues: [UpstreamSubtitleCue]
    init(cues: [VikadoSubtitleCue]) {
        self.id = "subtitles-0"; self.style = UpstreamTextStyle()
        self.cues = cues.map { UpstreamSubtitleCue(id: "cue-\($0.index)", start: $0.startSeconds, end: $0.endSeconds, text: $0.text) }
    }
}

private struct UpstreamSubtitleCue: Encodable { let id: String; let start: Double; let end: Double; let text: String }

private struct UpstreamTextStyle: Encodable {
    let fontFamily = "Inter"; let fontSize = 48.0; let fontWeight = 400; let italic = false
    let color = "#ffffff"; let outlineColor: String? = "#000000"; let outlineWidth = 2.0; let align = "center"
    enum CodingKeys: String, CodingKey {
        case fontFamily, fontSize, fontWeight, italic, color, backgroundColor, outlineColor, outlineWidth, align
    }
    func encode(to encoder: any Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        try c.encode(fontFamily, forKey: .fontFamily); try c.encode(fontSize, forKey: .fontSize)
        try c.encode(fontWeight, forKey: .fontWeight); try c.encode(italic, forKey: .italic)
        try c.encode(color, forKey: .color); try c.encodeNil(forKey: .backgroundColor)
        try c.encodeIfPresent(outlineColor, forKey: .outlineColor); try c.encode(outlineWidth, forKey: .outlineWidth)
        try c.encode(align, forKey: .align)
    }
}

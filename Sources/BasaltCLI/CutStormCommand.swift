import ArgumentParser
import BasaltCore
import Foundation

public struct CutStormCommand: AsyncParsableCommand {
    public static let configuration = CommandConfiguration(
        commandName: "cutstorm",
        abstract: "Native Basalt-to-Cut/Storm short-form video and karaoke caption adapter",
        subcommands: [
            Status.self,
            Presets.self,
            CreateProject.self,
            Export.self,
            Cancel.self,
        ]
    )

    public init() {}
}

extension CutStormCommand {
    public struct EndpointOptions: ParsableArguments {
        @Option(name: .long, help: "Cut/Storm base URL (defaults to CUTSTORM_BASE_URL or http://127.0.0.1:8000)")
        public var serverURL: String?

        @Flag(name: .long, help: "Allow private LAN/Docker hostnames (metadata/link-local remain blocked)")
        public var allowPrivateHost: Bool = false

        @Option(name: .long, help: "Explicitly allowed non-loopback hostnames")
        public var allowedHost: [String] = []

        @Option(name: .long, help: "Maximum upload size in bytes")
        public var maxUploadBytes: Int64?

        @Option(name: .long, help: "Request timeout in seconds")
        public var timeoutSeconds: Double?

        public init() {}

        public func resolveConfig() throws -> CutStormConfig {
            let env = CutStormConfig.fromEnvironment()
            let url: URL
            if let serverURL {
                guard let parsed = URL(string: serverURL) else {
                    throw ValidationError("Invalid --server-url value")
                }
                url = parsed
            } else {
                url = env.baseURL
            }
            let hosts = env.allowedHosts.union(allowedHost)
            return CutStormConfig(
                baseURL: url,
                defaultPreset: env.defaultPreset,
                allowPrivateHost: allowPrivateHost || env.allowPrivateHost,
                allowedHosts: hosts,
                maxUploadBytes: maxUploadBytes ?? env.maxUploadBytes,
                timeoutSeconds: timeoutSeconds ?? env.timeoutSeconds
            )
        }
    }

    public struct Status: AsyncParsableCommand {
        public static let configuration = CommandConfiguration(
            commandName: "status",
            abstract: "Check Cut/Storm reachability and redacted endpoint status"
        )

        @OptionGroup public var endpoint: EndpointOptions

        public init() {}

        public func run() async throws {
            let config = try endpoint.resolveConfig()
            let redacted = CutStormEndpointPolicy.redactedHost(of: config.baseURL)
            let snapshot: CutStormStatusSnapshot
            do throws(CutStormError) {
                _ = try CutStormEndpointPolicy.validateBaseURL(config)
                let health = try await URLSessionCutStormClient(config: config).health()
                snapshot = CutStormStatusSnapshot(
                    configured: true,
                    reachable: true,
                    redactedHost: redacted,
                    version: health.version
                )
            } catch {
                snapshot = CutStormStatusSnapshot(
                    configured: true,
                    reachable: false,
                    redactedHost: redacted,
                    errorCode: error.errorCode
                )
            }
            try CutStormCommand.printJSON(snapshot)
        }
    }

    public struct Presets: AsyncParsableCommand {
        public static let configuration = CommandConfiguration(
            commandName: "presets",
            abstract: "List available Cut/Storm caption presets"
        )

        @OptionGroup public var endpoint: EndpointOptions

        public init() {}

        public func run() async throws {
            let config = try endpoint.resolveConfig()
            let list = try await URLSessionCutStormClient(config: config).listPresets()
            try CutStormCommand.printJSON(list)
        }
    }
}

extension CutStormCommand {
    public struct CreateProject: AsyncParsableCommand {
        public static let configuration = CommandConfiguration(
            commandName: "create-project",
            abstract: "Create a Cut/Storm project with optional pre-aligned karaoke word timings"
        )

        @OptionGroup public var endpoint: EndpointOptions

        @Option(name: .long, help: "Source video file path")
        public var video: String

        @Option(name: .long, help: "Project display name")
        public var name: String = "Basalt Short"

        @Option(name: .long, help: "Cut/Storm preset identifier (default: shorts)")
        public var preset: String = CutStormConfig.defaultPreset

        @Option(name: .long, help: "Optional ISO-639 language code")
        public var language: String?

        @Option(name: .long, help: "Optional voiceover audio file path")
        public var voice: String?

        @Option(name: .long, help: "Optional background music file path")
        public var music: String?

        @Option(name: .long, help: "Optional sound effects file path")
        public var effects: String?

        @Option(name: .long, help: "Source video volume (0.0...2.0)")
        public var sourceVolume: Double = 1.0

        @Option(name: .long, help: "Optional JSON file containing CutStormSegment[] or WordTimestamp[]")
        public var transcriptJSON: String?

        public init() {}

        public func run() async throws {
            let config = try endpoint.resolveConfig()
            let maxBytes = Int(min(config.maxUploadBytes, Int64(Int.max)))
            let videoData = try PosixIO.readRegularFile(path: video, maxBytes: maxBytes)
            let videoFile = CutStormUploadFile(
                fieldName: "video",
                filename: URL(fileURLWithPath: video).lastPathComponent,
                contentType: "video/mp4",
                data: videoData
            )
            let (trackFiles, trackSpecs) = try CutStormCommand.loadTracks(
                voice: voice,
                music: music,
                effects: effects,
                maxBytes: maxBytes
            )
            let segments = try transcriptJSON.map { try CutStormCommand.loadSegments(path: $0) }
            let manifestRequest = CutStormManifestRequest(
                name: name,
                preset: preset,
                language: language,
                audio: CutStormAudioMix(
                    subtitles: voice != nil ? .voice : .source,
                    sourceVolume: sourceVolume,
                    tracks: trackSpecs
                ),
                trackFileCount: trackFiles.count,
                segments: segments
            )
            let manifest = try CutStormManifestBuilder.buildManifest(manifestRequest, defaultPreset: config.defaultPreset)
            let payload = CutStormCreateProjectPayload(video: videoFile, tracks: trackFiles, manifest: manifest)
            let created = try await URLSessionCutStormClient(config: config).createProject(payload)
            try CutStormCommand.printJSON(created)
        }
    }

    public struct Export: AsyncParsableCommand {
        public static let configuration = CommandConfiguration(
            commandName: "export",
            abstract: "Trigger a Cut/Storm short export and optionally download the artifact"
        )

        @OptionGroup public var endpoint: EndpointOptions

        @Option(name: .long, help: "Cut/Storm video_id")
        public var videoID: String

        @Option(name: .long, help: "Output format: mp4 or gif")
        public var format: String = CutStormExportFormat.mp4.rawValue

        @Option(name: .long, help: "Optional preset override")
        public var preset: String?

        @Option(name: .long, help: "Optional quality label")
        public var quality: String?

        @Option(name: .long, help: "Optional output path to download the rendered artifact")
        public var out: String?

        public init() {}

        public func run() async throws {
            guard let parsedFormat = CutStormExportFormat(rawValue: format.lowercased()) else {
                throw ValidationError("Invalid --format '\(format)'. Expected: mp4, gif")
            }
            let config = try endpoint.resolveConfig()
            let client = URLSessionCutStormClient(config: config)
            let request = CutStormExportRequest(
                videoID: videoID,
                format: parsedFormat,
                preset: preset,
                quality: quality
            )
            let response = try await client.export(request: request)
            if let out {
                let data = try await client.download(videoID: response.videoID, maxBytes: config.maxUploadBytes)
                try PosixIO.writeAtomic(data: data, to: URL(fileURLWithPath: out))
            }
            try CutStormCommand.printJSON(response)
        }
    }

    public struct Cancel: AsyncParsableCommand {
        public static let configuration = CommandConfiguration(
            commandName: "cancel",
            abstract: "Cancel an active Cut/Storm export job"
        )

        @OptionGroup public var endpoint: EndpointOptions

        @Option(name: .long, help: "Cut/Storm video_id")
        public var videoID: String

        public init() {}

        public func run() async throws {
            let config = try endpoint.resolveConfig()
            try await URLSessionCutStormClient(config: config).cancelExport(videoID: videoID)
            try CutStormCommand.printJSON(["video_id": videoID, "status": "cancelled"])
        }
    }
}

private extension CutStormCommand {
    static func loadTracks(
        voice: String?,
        music: String?,
        effects: String?,
        maxBytes: Int
    ) throws -> ([CutStormUploadFile], [CutStormAudioTrackSpec]) {
        var files: [CutStormUploadFile] = []
        var specs: [CutStormAudioTrackSpec] = []
        let candidates: [(CutStormTrackRole, String?)] = [(.voice, voice), (.music, music), (.effects, effects)]
        for (role, path) in candidates {
            guard let path else { continue }
            let data = try PosixIO.readRegularFile(path: path, maxBytes: maxBytes)
            let name = URL(fileURLWithPath: path).lastPathComponent
            files.append(CutStormUploadFile(fieldName: "tracks", filename: name, contentType: "audio/mpeg", data: data))
            specs.append(CutStormAudioTrackSpec(role: role, volume: 1.0))
        }
        return (files, specs)
    }

    static func loadSegments(path: String) throws -> [CutStormSegment] {
        let raw = try PosixIO.readRegularFile(path: path, maxBytes: 4 * 1024 * 1024)
        let decoder = JSONDecoder()
        if let segments = try? decoder.decode([CutStormSegment].self, from: raw) {
            return try CutStormManifestBuilder.validateSegments(segments)
        }
        if let words = try? decoder.decode([WordTimestamp].self, from: raw) {
            return try CutStormManifestBuilder.alignWordTimestamps(words)
        }
        throw ValidationError("Invalid transcript JSON; expected CutStormSegment[] or WordTimestamp[]")
    }

    static func printJSON<T: Encodable>(_ value: T) throws {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        let data = try encoder.encode(value)
        print(String(decoding: data, as: UTF8.self))
    }
}

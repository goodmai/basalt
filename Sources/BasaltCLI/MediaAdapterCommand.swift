import ArgumentParser
@preconcurrency import AVFoundation
import BasaltCore
import BasaltServer
import Foundation

public struct MediaAdapterCommand: AsyncParsableCommand {
    public static let configuration = CommandConfiguration(
        commandName: "media",
        abstract: "Media editor and render service adapters",
        subcommands: [Vikado.self, CutStormCommand.self]
    )

    public init() {}
}

extension MediaAdapterCommand {
    public struct Vikado: AsyncParsableCommand {
        public static let configuration = CommandConfiguration(
            commandName: "vikado",
            abstract: "Native Basalt-to-Vikado video editor and render service adapter",
            subcommands: [
                Status.self,
                ExportProject.self,
                Render.self,
                Job.self,
                Cancel.self,
                Download.self,
            ]
        )

        public init() {}
    }

    public struct EndpointOptions: ParsableArguments {
        @Option(name: .long, help: "Vikado base URL (loopback http://127.0.0.1:<port> or https:// with proxy auth)")
        public var serverURL: String?

        @Option(name: .long, help: "Authenticated proxy header name for non-loopback https:// endpoints")
        public var authHeaderName: String?

        @Option(name: .long, help: "Authenticated proxy header value for non-loopback https:// endpoints")
        public var authHeaderValue: String?

        @Option(name: .long, help: "Maximum upload size in bytes (defaults to VIKADO_MAX_UPLOAD_BYTES)")
        public var maxUploadBytes: Int64?

        public init() {}

        public func resolveConfig() throws -> VikadoConfig {
            let env = VikadoConfig.fromEnvironment()
            let url: URL
            if let serverURL {
                guard let parsed = URL(string: serverURL) else {
                    throw ValidationError("Invalid --server-url value")
                }
                url = parsed
            } else {
                url = env.baseURL
            }
            let auth: VikadoProxyAuth?
            if let name = authHeaderName, let value = authHeaderValue {
                auth = VikadoProxyAuth(headerName: name, headerValue: value)
            } else {
                auth = env.proxyAuth
            }
            return VikadoConfig(
                baseURL: url,
                proxyAuth: auth,
                maxUploadBytes: maxUploadBytes ?? env.maxUploadBytes
            )
        }
    }

    public struct Status: AsyncParsableCommand {
        public static let configuration = CommandConfiguration(
            commandName: "status",
            abstract: "Inspect redacted Vikado server reachability and exact version/schema compatibility"
        )

        @OptionGroup public var endpoint: EndpointOptions

        public init() {}

        public func run() async throws {
            let config = try endpoint.resolveConfig()
            let actor = VikadoClientActor(config: config)
            let snapshot = await actor.checkStatus()
            try MediaAdapterCommand.printJSON(snapshot)
        }
    }
}

extension MediaAdapterCommand {
    public struct ExportProject: AsyncParsableCommand {
        public static let configuration = CommandConfiguration(
            commandName: "export-project",
            abstract: "Export a deterministic Vikado v1 .vikado.json locally with zero network calls"
        )

        @Option(name: .long, help: "Project identifier")
        public var id: String = "basalt-project"

        @Option(name: .long, help: "Project display name")
        public var name: String = "Basalt Export"

        @Option(name: .long, help: "Input video file path")
        public var video: [String] = []

        @Option(name: .long, help: "Input audio file path")
        public var audio: [String] = []

        @Option(name: .long, help: "Optional SRT subtitle file path")
        public var srt: String?

        @Option(name: .long, help: "Preset: landscape16x9, reel9x16, square1x1")
        public var preset: String = VikadoRenderPreset.landscape16x9.rawValue

        @Option(name: .long, help: "Quality: draft, standard, high")
        public var quality: String = VikadoRenderQuality.standard.rawValue

        @Option(name: .long, help: "Output .vikado.json path")
        public var out: String

        public init() {}

        public func run() async throws {
            let parsedPreset = try MediaAdapterCommand.parsePreset(preset)
            let parsedQuality = try MediaAdapterCommand.parseQuality(quality)
            let assets = try await MediaAdapterCommand.readLocalAssets(videos: video, audios: audio, maxBytes: VikadoConfig.defaultMaxUploadBytes)
            let srtText = try srt.map { path in
                let raw = try PosixIO.readRegularFile(path: path, maxBytes: 4 * 1024 * 1024)
                return String(decoding: raw, as: UTF8.self)
            }
            let doc = try VikadoProjectBuilder.buildProject(
                id: id,
                name: name,
                preset: parsedPreset,
                quality: parsedQuality,
                assets: assets.map(\.ref),
                srtContent: srtText
            )
            let json = try VikadoProjectBuilder.exportLocalProjectJSON(doc)
            try PosixIO.writeAtomic(data: json, to: URL(fileURLWithPath: out))
            print("Exported \(out) (\(json.count) bytes, sha256=\(CanonicalManifestDigest.sha256Hex(of: json)))")
        }
    }

    public struct Render: AsyncParsableCommand {
        public static let configuration = CommandConfiguration(
            commandName: "render",
            abstract: "Submit a Vikado v1 render job and optionally download the verified MP4"
        )

        @OptionGroup public var endpoint: EndpointOptions

        @Option(name: .long, help: "Project name")
        public var name: String = "Basalt Render"

        @Option(name: .long, help: "Input video file path")
        public var video: [String] = []

        @Option(name: .long, help: "Input audio file path")
        public var audio: [String] = []

        @Option(name: .long, help: "Optional SRT subtitle file path")
        public var srt: String?

        @Option(name: .long, help: "Preset: landscape16x9, reel9x16, square1x1")
        public var preset: String = VikadoRenderPreset.landscape16x9.rawValue

        @Option(name: .long, help: "Quality: draft, standard, high")
        public var quality: String = VikadoRenderQuality.standard.rawValue

        @Option(name: .long, help: "Output MP4 path")
        public var out: String?

        @Option(name: .long, help: "Postiz target integration IDs (requires --postiz-confirm)")
        public var postizIntegrations: [String] = []

        @Option(name: .long, help: "Postiz transfer mode: draft, schedule, now")
        public var postizMode: String = VikadoPostizMode.draft.rawValue

        @Flag(name: .long, help: "Explicit user confirmation for Postiz handoff")
        public var postizConfirm: Bool = false

        public init() {}

        public func run() async throws {
            if !postizIntegrations.isEmpty && !postizConfirm {
                throw ValidationError("Postiz transfer requires explicit --postiz-confirm authorization")
            }
            let config = try endpoint.resolveConfig()
            let parsedPreset = try MediaAdapterCommand.parsePreset(preset)
            let parsedQuality = try MediaAdapterCommand.parseQuality(quality)
            let loaded = try await MediaAdapterCommand.readLocalAssets(
                videos: video,
                audios: audio,
                maxBytes: config.maxUploadBytes
            )
            let srtText = try srt.map { path in
                let raw = try PosixIO.readRegularFile(path: path, maxBytes: 4 * 1024 * 1024)
                return String(decoding: raw, as: UTF8.self)
            }
            let doc = try VikadoProjectBuilder.buildProject(
                id: "cli-\(UUID().uuidString.prefix(8))",
                name: name,
                preset: parsedPreset,
                quality: parsedQuality,
                assets: loaded.map(\.ref),
                srtContent: srtText
            )
            let actor = VikadoClientActor(config: config)
            let owner = VikadoJobOwner(
                accountID: "cli-owner",
                sessionID: "cli-\(UUID().uuidString)",
                requestID: UUID().uuidString
            )
            let summary = try await actor.submitRender(project: doc, assets: loaded.map(\.upload), owner: owner)
            if let out {
                let (mp4, receipt) = try await MediaAdapterCommand.waitAndDownload(
                    actor: actor,
                    jobID: summary.jobID,
                    accountID: owner.accountID
                )
                try PosixIO.writeAtomic(data: mp4, to: URL(fileURLWithPath: out))
                if postizConfirm, !postizIntegrations.isEmpty {
                    guard let mode = VikadoPostizMode(rawValue: postizMode) else {
                        throw ValidationError("Invalid --postiz-mode '\(postizMode)'")
                    }
                    let consent = VikadoToPostizConsent(
                        vikadoJobID: summary.jobID,
                        artifactSHA256: receipt.localSHA256,
                        postizIntegrationIDs: postizIntegrations,
                        mode: mode,
                        confirmedByUser: true,
                        confirmedAtMs: Int64(Date().timeIntervalSince1970 * 1000)
                    )
                    _ = try await actor.verifyPostizHandoff(consent, accountID: owner.accountID)
                }
            }
            try MediaAdapterCommand.printJSON(summary)
        }
    }
}

extension MediaAdapterCommand {
    public struct Job: AsyncParsableCommand {
        public static let configuration = CommandConfiguration(commandName: "job", abstract: "Inspect a Vikado job")
        @OptionGroup public var endpoint: EndpointOptions
        @Option(name: .long, help: "Vikado job ID") public var id: String
        public init() {}

        public func run() async throws {
            let config = try endpoint.resolveConfig()
            let validated = try VikadoEndpointPolicy.validate(baseURL: config.baseURL, proxyAuth: config.proxyAuth)
            let transport = URLSessionVikadoTransport()
            let remote = try await transport.jobStatus(endpoint: validated, auth: config.proxyAuth, jobID: id)
            try MediaAdapterCommand.printJSON(remote)
        }
    }

    public struct Cancel: AsyncParsableCommand {
        public static let configuration = CommandConfiguration(commandName: "cancel", abstract: "Cancel a Vikado render job")
        @OptionGroup public var endpoint: EndpointOptions
        @Option(name: .long, help: "Vikado job ID") public var id: String
        public init() {}

        public func run() async throws {
            let config = try endpoint.resolveConfig()
            let validated = try VikadoEndpointPolicy.validate(baseURL: config.baseURL, proxyAuth: config.proxyAuth)
            let transport = URLSessionVikadoTransport()
            let remote = try await transport.cancelJob(endpoint: validated, auth: config.proxyAuth, jobID: id)
            try MediaAdapterCommand.printJSON(remote)
        }
    }

    public struct Download: AsyncParsableCommand {
        public static let configuration = CommandConfiguration(commandName: "download", abstract: "Download and verify a rendered MP4")
        @OptionGroup public var endpoint: EndpointOptions
        @Option(name: .long, help: "Vikado job ID") public var id: String
        @Option(name: .long, help: "Destination MP4 file path") public var out: String
        @Option(name: .long, help: "Optional trusted manifest SHA-256 hex") public var expectedSHA256: String?
        @Option(name: .long, help: "Optional trusted manifest byte count") public var expectedBytes: Int64?
        public init() {}

        public func run() async throws {
            let config = try endpoint.resolveConfig()
            let validated = try VikadoEndpointPolicy.validate(baseURL: config.baseURL, proxyAuth: config.proxyAuth)
            let transport = URLSessionVikadoTransport()
            let payload = try await transport.downloadOutput(
                endpoint: validated, auth: config.proxyAuth, jobID: id, maxDownloadBytes: config.maxDownloadBytes
            )
            guard VikadoMP4Inspector.hasValidMP4Structure(payload.data) else {
                throw VikadoError.invalidDownloadedMedia(reason: "downloaded MP4 failed ftyp/moov verification")
            }
            let actualSHA = CanonicalManifestDigest.sha256Hex(of: payload.data)
            let actualBytes = Int64(payload.data.count)
            let hasSHA = expectedSHA256 != nil
            let hasBytes = expectedBytes != nil
            if hasSHA != hasBytes {
                throw ValidationError("Both --expected-sha256 and --expected-bytes must be provided together")
            }
            if let expectedSHA256, let expectedBytes {
                let trimmedSHA = expectedSHA256.trimmingCharacters(in: .whitespacesAndNewlines)
                guard !trimmedSHA.isEmpty, VikadoProjectBuilder.isValidSHA256Hex(trimmedSHA), expectedBytes > 0 else {
                    throw ValidationError("Invalid --expected-sha256 or --expected-bytes value")
                }
                guard actualSHA == trimmedSHA.lowercased(), actualBytes == expectedBytes else {
                    throw VikadoError.manifestMismatch(reason: "downloaded MP4 mismatched trusted manifest")
                }
            }
            try PosixIO.writeAtomic(data: payload.data, to: URL(fileURLWithPath: out))
            print("Saved \(out) (\(actualBytes) bytes, localSHA256=\(actualSHA))")
        }
    }
}

private extension MediaAdapterCommand {
    struct LoadedAsset {
        let ref: VikadoAssetRef
        let upload: VikadoUploadAsset
    }

    static func waitAndDownload(
        actor: VikadoClientActor,
        jobID: String,
        accountID: String
    ) async throws -> (data: Data, receipt: VikadoLocalDownloadReceipt) {
        let stream = try await actor.subscribe(jobID: jobID, accountID: accountID)
        for await event in stream {
            if event.phase == .verifiedDownload || event.phase == .completed {
                return try await actor.downloadVerifiedOutput(jobID: jobID, accountID: accountID)
            }
            if event.phase == .failed {
                throw VikadoError.providerFailed(status: 502, reason: event.message ?? "render failed")
            }
            if event.phase == .cancelled {
                throw VikadoError.cancelled
            }
        }
        return try await actor.downloadVerifiedOutput(jobID: jobID, accountID: accountID)
    }

    static func parsePreset(_ raw: String) throws -> VikadoRenderPreset {
        guard let preset = VikadoRenderPreset(rawValue: raw) else {
            throw ValidationError("Invalid preset '\(raw)'. Expected: landscape16x9, reel9x16, square1x1")
        }
        return preset
    }

    static func parseQuality(_ raw: String) throws -> VikadoRenderQuality {
        guard let quality = VikadoRenderQuality(rawValue: raw) else {
            throw ValidationError("Invalid quality '\(raw)'. Expected: draft, standard, high")
        }
        guard quality != .lossless else {
            throw ValidationError("Quality 'lossless' is not supported by upstream Vikado v1. Expected: draft, standard, high")
        }
        return quality
    }

    static func readLocalAssets(videos: [String], audios: [String], maxBytes: Int64) async throws -> [LoadedAsset] {
        let limit = Int(min(maxBytes, Int64(Int.max)))
        var loaded: [LoadedAsset] = []
        for (idx, path) in videos.enumerated() {
            let data = try PosixIO.readRegularFile(path: path, maxBytes: limit)
            let url = URL(fileURLWithPath: path)
            let probed = try await probeMediaMetadata(url: url, kind: .video)
            let sha = CanonicalManifestDigest.sha256Hex(of: data)
            let name = url.lastPathComponent
            let assetID = "video-\(idx)"
            loaded.append(LoadedAsset(
                ref: VikadoAssetRef(
                    id: assetID, kind: .video, filename: name, sha256Hex: sha,
                    byteCount: Int64(data.count), durationSeconds: probed.durationSeconds
                ).withAudio(probed.hasAudio),
                upload: VikadoUploadAsset(assetID: assetID, filename: name, contentType: "video/mp4", data: data, expectedSHA256: sha)
            ))
        }
        for (idx, path) in audios.enumerated() {
            let data = try PosixIO.readRegularFile(path: path, maxBytes: limit)
            let url = URL(fileURLWithPath: path)
            let probed = try await probeMediaMetadata(url: url, kind: .audio)
            let sha = CanonicalManifestDigest.sha256Hex(of: data)
            let name = url.lastPathComponent
            let assetID = "audio-\(idx)"
            loaded.append(LoadedAsset(
                ref: VikadoAssetRef(
                    id: assetID, kind: .audio, filename: name, sha256Hex: sha,
                    byteCount: Int64(data.count), durationSeconds: probed.durationSeconds
                ).withAudio(true),
                upload: VikadoUploadAsset(assetID: assetID, filename: name, contentType: "audio/mpeg", data: data, expectedSHA256: sha)
            ))
        }
        return loaded
    }

    static func printJSON<T: Encodable>(_ value: T) throws {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        let data = try encoder.encode(value)
        print(String(decoding: data, as: UTF8.self))
    }
}

package extension MediaAdapterCommand {
    struct ProbedMediaMetadata: Sendable, Equatable {
        let durationSeconds: Double
        let hasAudio: Bool
    }

    static func probeMediaMetadata(url: URL, kind: VikadoAssetKind) async throws -> ProbedMediaMetadata {
        let asset = AVURLAsset(url: url)
        let cmDuration: CMTime
        let audioTracks: [AVAssetTrack]
        let videoTracks: [AVAssetTrack]
        do {
            cmDuration = try await asset.load(.duration)
            audioTracks = try await asset.loadTracks(withMediaType: .audio)
            videoTracks = try await asset.loadTracks(withMediaType: .video)
        } catch {
            throw ValidationError("Unreadable media file '\(url.lastPathComponent)': \(error.localizedDescription)")
        }
        let duration = cmDuration.seconds
        guard cmDuration.isNumeric, !cmDuration.isIndefinite, duration.isFinite, duration > 0 else {
            throw ValidationError("Media file '\(url.lastPathComponent)' has invalid or unreadable duration")
        }
        if kind == .video {
            guard !videoTracks.isEmpty else {
                throw ValidationError("Video file '\(url.lastPathComponent)' contains no readable video track")
            }
            return ProbedMediaMetadata(durationSeconds: duration, hasAudio: !audioTracks.isEmpty)
        }
        if kind == .audio {
            guard !audioTracks.isEmpty else {
                throw ValidationError("Audio file '\(url.lastPathComponent)' contains no readable audio track")
            }
            return ProbedMediaMetadata(durationSeconds: duration, hasAudio: true)
        }
        throw ValidationError("Unsupported media kind '\(kind.rawValue)' for '\(url.lastPathComponent)'")
    }
}

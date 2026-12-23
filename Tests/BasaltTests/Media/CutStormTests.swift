@testable import BasaltCLI
@testable import BasaltCore
@testable import BasaltServer
import Foundation
import HTTPTypes
import Hummingbird
import HummingbirdTesting
import NIOCore
import Synchronization
import Testing

private actor MockCutStormClient: CutStormClientProtocol {
    var healthResponse = CutStormHealthResponse(status: "ok", version: "1.0.0")
    var presetsResponse: [CutStormPreset] = [CutStormPreset(id: "shorts", name: "Shorts 9:16", aspectRatio: "9:16")]
    var projectResponse = CutStormProjectResult(
        videoID: "vid-123",
        url: "/?project=vid-123",
        editorURL: "http://127.0.0.1:8000/?project=vid-123"
    )
    var exportResponse = CutStormExportResponse(jobID: "job-456", videoID: "vid-123", status: "queued")
    var downloadData = Data("fake-mp4-bytes".utf8)
    var calls: [String] = []
    var lastCreatedPayload: CutStormCreateProjectPayload?
    var lastTranscriptSegments: [CutStormSegment]?

    func totalCalls() -> Int { calls.count }

    func health() async throws(CutStormError) -> CutStormHealthResponse {
        calls.append("health")
        return healthResponse
    }

    func listPresets() async throws(CutStormError) -> [CutStormPreset] {
        calls.append("listPresets")
        return presetsResponse
    }

    func createProject(_ payload: CutStormCreateProjectPayload) async throws(CutStormError) -> CutStormProjectResult {
        calls.append("createProject")
        lastCreatedPayload = payload
        return projectResponse
    }

    func updateTranscript(videoID: String, segments: [CutStormSegment]) async throws(CutStormError) {
        calls.append("updateTranscript:\(videoID)")
        lastTranscriptSegments = segments
    }

    func export(request: CutStormExportRequest) async throws(CutStormError) -> CutStormExportResponse {
        calls.append("export:\(request.videoID)")
        return exportResponse
    }

    func cancelExport(videoID: String) async throws(CutStormError) {
        calls.append("cancelExport:\(videoID)")
    }

    func download(videoID: String, maxBytes: Int64) async throws(CutStormError) -> Data {
        calls.append("download:\(videoID)")
        return downloadData
    }
}

@Suite("CutStorm endpoint policy and SSRF defenses")
struct CutStormEndpointPolicyTests {
    @Test("Allows loopback HTTP endpoints and strips trailing slashes")
    func allowsLoopback() throws {
        for raw in ["http://127.0.0.1:8000/", "http://localhost:8000", "http://[::1]:8000/sub/"] {
            let cfg = CutStormConfig(baseURL: try #require(URL(string: raw)))
            let validated = try CutStormEndpointPolicy.validateBaseURL(cfg)
            #expect(validated.isLoopback)
            #expect(!validated.baseURL.absoluteString.hasSuffix("/"))
        }
    }

    @Test("Rejects non-HTTP schemes, embedded credentials, query strings, and fragments")
    func rejectsUnsafeBaseURLs() throws {
        let rejected = [
            "file:///etc/passwd",
            "ftp://127.0.0.1:8000",
            "data:text/plain,hi",
            "http://user:pass@127.0.0.1:8000",
            "http://127.0.0.1:8000?token=secret",
            "http://127.0.0.1:8000#frag",
        ]
        for raw in rejected {
            let cfg = CutStormConfig(baseURL: try #require(URL(string: raw)), allowPrivateHost: true)
            #expect(throws: CutStormError.self) {
                _ = try CutStormEndpointPolicy.validateBaseURL(cfg)
            }
        }
    }

    @Test("Always blocks metadata, link-local, and unspecified addresses even when private hosts are opted in")
    func blocksMetadataEvenWithOptIn() throws {
        let blocked = [
            "http://169.254.169.254/latest/meta-data",
            "http://169.254.169.254:8000",
            "http://2852039166:8000",
            "http://0.0.0.0:8000",
            "http://[::]:8000",
            "http://[fe80::1]:8000",
            "http://[::ffff:169.254.169.254]:8000",
            "http://metadata.google.internal:8000",
        ]
        for raw in blocked {
            let cfg = CutStormConfig(baseURL: try #require(URL(string: raw)), allowPrivateHost: true)
            #expect(throws: CutStormError.self) {
                _ = try CutStormEndpointPolicy.validateBaseURL(cfg)
            }
        }
    }

    @Test("Gates private RFC1918 hosts behind allowPrivateHost and public hosts behind allowlist + HTTPS")
    func enforcesAllowlistAndPrivateOptIn() throws {
        let privateURL = try #require(URL(string: "http://10.0.0.12:8000"))
        #expect(throws: CutStormError.self) {
            _ = try CutStormEndpointPolicy.validateBaseURL(CutStormConfig(baseURL: privateURL))
        }
        let allowedPrivate = try CutStormEndpointPolicy.validateBaseURL(
            CutStormConfig(baseURL: privateURL, allowPrivateHost: true)
        )
        #expect(!allowedPrivate.isLoopback)

        let publicHTTP = try #require(URL(string: "http://cut.example.com"))
        #expect(throws: CutStormError.self) {
            _ = try CutStormEndpointPolicy.validateBaseURL(
                CutStormConfig(baseURL: publicHTTP, allowedHosts: ["cut.example.com"])
            )
        }
        let publicHTTPS = try #require(URL(string: "https://cut.example.com"))
        #expect(throws: CutStormError.self) {
            _ = try CutStormEndpointPolicy.validateBaseURL(CutStormConfig(baseURL: publicHTTPS))
        }
        let validatedPublic = try CutStormEndpointPolicy.validateBaseURL(
            CutStormConfig(baseURL: publicHTTPS, allowedHosts: ["CUT.EXAMPLE.COM"])
        )
        #expect(validatedPublic.redactedHost == "https://cut.example.com")
    }

    @Test("Validates fetch-url targets and builds safe editor deep-links")
    func validatesFetchURLAndEditorLink() throws {
        #expect(throws: CutStormError.self) {
            _ = try CutStormEndpointPolicy.validateFetchURL("/etc/passwd")
        }
        #expect(throws: CutStormError.self) {
            _ = try CutStormEndpointPolicy.validateFetchURL("http://127.0.0.1:8000/a.mp4")
        }
        #expect(throws: CutStormError.self) {
            _ = try CutStormEndpointPolicy.validateFetchURL("http://169.254.169.254/latest", allowPrivateHost: true)
        }
        let ok = try CutStormEndpointPolicy.validateFetchURL("https://cdn.example.com/video.mp4?sig=1")
        #expect(ok.host == "cdn.example.com")

        let editor = try CutStormEndpointPolicy.projectEditorURL(baseURL: CutStormConfig.defaultBaseURL, videoID: "proj_42")
        #expect(editor.absoluteString == "http://127.0.0.1:8000/?project=proj_42")
        #expect(throws: CutStormError.self) {
            _ = try CutStormEndpointPolicy.projectEditorURL(baseURL: CutStormConfig.defaultBaseURL, videoID: "../escape")
        }
    }

    @Test("Redacts embedded secrets from CutStormError descriptions")
    func redactsSecretsInErrors() {
        let leaked = "failed with key sk-proj-0123456789abcdefghijklmnopqrstuvwxyz"
        let message = CutStormError.providerFailed(status: 500, reason: leaked).errorDescription ?? ""
        #expect(!message.contains("sk-proj-0123456789"))
        #expect(message.contains("[REDACTED"))
    }
}

@Suite("CutStorm manifest builder and karaoke alignment")
struct CutStormManifestTests {
    @Test("Aligns ASR words into monotonic 3-word karaoke segments and skips blank tokens")
    func alignsMonotonicKaraokeChunks() throws {
        let words = [
            WordTimestamp(word: "Hello", start: 0.0, end: 0.4),
            WordTimestamp(word: "   \n", start: 0.4, end: 0.45),
            WordTimestamp(word: "overlapping", start: 0.2, end: 0.8),
            WordTimestamp(word: "world!", start: 0.7, end: 1.1),
            WordTimestamp(word: "Next", start: 1.5, end: 1.9),
        ]
        let segments = try CutStormManifestBuilder.alignWordTimestamps(words, maxWordsPerSegment: 3)
        #expect(segments.count == 2)
        #expect(segments[0].text == "Hello overlapping world!")
        #expect(segments[0].words.count == 3)
        #expect(segments[0].words[1].start == 0.4)
        #expect(segments[0].words[2].start == 0.8)
        #expect(segments[1].text == "Next")
        #expect(segments[1].start == 1.5)
    }

    @Test("Falls back to evenly distributed words when Transcription only has segments")
    func buildsFromSegmentOnlyTranscription() throws {
        let transcription = Transcription(
            text: "one two three",
            language: "en",
            segments: [Transcription.Segment(start: 1.0, end: 4.0, text: "one two three")],
            words: []
        )
        let built = try CutStormManifestBuilder.buildSegments(from: transcription)
        #expect(built.count == 1)
        #expect(built[0].words.count == 3)
        #expect(built[0].words[0].start == 1.0)
        #expect(built[0].words[2].end == 4.0)
        #expect(built[0].words[0].end <= built[0].words[1].start)
    }

    @Test("Preserves valid UTF-8 boundaries when truncating multibyte text and strips control characters")
    func utf8SafeSanitization() {
        let raw = "Привет\u{0007} мир 🌍🚀!"
        let sanitized = CutStormManifestBuilder.sanitizeText(raw, maxBytes: 15)
        #expect(sanitized.utf8.count <= 15)
        #expect(!sanitized.contains("\u{0007}"))
        #expect(String(decoding: Array(sanitized.utf8), as: UTF8.self) == sanitized)
    }

    @Test("Rejects mismatched track counts, inverted segments, invalid volumes, and bad language tags")
    func rejectsInvalidManifestInputs() throws {
        let mismatch = CutStormManifestRequest(
            name: "Short",
            audio: CutStormAudioMix(tracks: [CutStormAudioTrackSpec(role: .voice, volume: 1.0)]),
            trackFileCount: 0
        )
        #expect(throws: CutStormError.self) {
            _ = try CutStormManifestBuilder.buildManifest(mismatch)
        }
        let badLang = CutStormManifestRequest(name: "Short", language: "english!!")
        #expect(throws: CutStormError.self) {
            _ = try CutStormManifestBuilder.buildManifest(badLang)
        }
        let badVolume = CutStormManifestRequest(name: "Short", audio: CutStormAudioMix(sourceVolume: 9.0))
        #expect(throws: CutStormError.self) {
            _ = try CutStormManifestBuilder.buildManifest(badVolume)
        }
        let inverted = [CutStormSegment(start: 2.0, end: 1.0, text: "oops")]
        #expect(throws: CutStormError.self) {
            _ = try CutStormManifestBuilder.validateSegments(inverted)
        }
        let tooMany = (0 ... CutStormManifestBuilder.maxSegments).map {
            CutStormSegment(start: Double($0), end: Double($0) + 0.5, text: "w")
        }
        #expect(throws: CutStormError.self) {
            _ = try CutStormManifestBuilder.validateSegments(tooMany)
        }
    }

    @Test("Encodes manifest JSON with upstream snake_case keys")
    func encodesManifestKeys() throws {
        let manifest = try CutStormManifestBuilder.buildManifest(CutStormManifestRequest(
            name: "Launch Reel",
            preset: "shorts",
            language: "EN",
            audio: CutStormAudioMix(
                subtitles: .voice,
                sourceVolume: 0.25,
                tracks: [CutStormAudioTrackSpec(role: .voice, volume: 1.0)]
            ),
            trackFileCount: 1,
            segments: [CutStormSegment(start: 0.0, end: 0.5, text: "Hi", words: [CutStormWordTiming(start: 0.0, end: 0.5, text: "Hi")])]
        ))
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        let json = try JSONSerialization.jsonObject(with: encoder.encode(manifest)) as? [String: Any]
        #expect(json?["source_volume"] as? Double == 0.25)
        #expect(json?["language"] as? String == "en")
        #expect(json?["subtitles"] as? String == "voice")
    }
}

@Suite("CutStorm response parser and HTTP client")
struct CutStormClientTests {
    @Test("Parses presets across array, wrapped object, and string list upstream shapes")
    func parsesPresetShapes() throws {
        let objArray = Data(#"[{"id":"shorts","name":"Shorts","aspect_ratio":"9:16"}]"#.utf8)
        let wrapped = Data(#"{"presets":[{"id":"reel","name":"Reel"}]}"#.utf8)
        let names = Data(#"["tiktok","square"]"#.utf8)
        #expect(try CutStormResponseParser.parsePresets(objArray).first?.aspectRatio == "9:16")
        #expect(try CutStormResponseParser.parsePresets(wrapped).first?.id == "reel")
        #expect(try CutStormResponseParser.parsePresets(names).count == 2)
        #expect(throws: CutStormError.self) {
            _ = try CutStormResponseParser.parsePresets(Data("not-json".utf8))
        }
    }

    @Test("Rejects malformed responses, unsafe video_id, oversized payloads, and invalid progress percentages")
    func rejectsMalformedResponses() throws {
        #expect(throws: CutStormError.self) {
            _ = try CutStormResponseParser.parseProjectCreated(
                Data(#"{"video_id":"../bad","url":"/?project=x"}"#.utf8),
                baseURL: CutStormConfig.defaultBaseURL
            )
        }
        #expect(throws: CutStormError.self) {
            _ = try CutStormResponseParser.parseHealth(Data(#"{"status":"ok"}"#.utf8), maxBytes: 4)
        }
        #expect(throws: CutStormError.self) {
            _ = try CutStormResponseParser.parseProgressEvent(Data(#"{"phase":"encode","percent":150}"#.utf8))
        }
        let okEvent = try CutStormResponseParser.parseProgressEvent(Data(#"{"phase":"encode","percent":42.5}"#.utf8))
        #expect(okEvent.percent == 42.5)
    }

    @Test("Sanitizes multipart headers and round-trips client endpoints over StubURLProtocol")
    func clientRoundTripAndMultipartSanitization() async throws {
        let host = StubURLProtocol.host { request, _ in
            let path = request.url?.path ?? ""
            if path == "/health" {
                return (200, ["Content-Type": "application/json"], Data(#"{"status":"ok","version":"2.1"}"#.utf8))
            }
            if path == "/api/presets" {
                return (200, ["Content-Type": "application/json"], Data(#"[{"id":"shorts","name":"Shorts"}]"#.utf8))
            }
            if path == "/api/projects" {
                return (201, ["Content-Type": "application/json"], Data(#"{"video_id":"clip_01","url":"/?project=clip_01"}"#.utf8))
            }
            if path == "/api/export" {
                return (202, ["Content-Type": "application/json"], Data(#"{"job_id":"job_9","video_id":"clip_01","status":"queued"}"#.utf8))
            }
            if path == "/api/export/clip_01/cancel" {
                return (204, [:], Data())
            }
            if path == "/api/download/clip_01" {
                return (200, ["Content-Type": "video/mp4"], Data("MP4!".utf8))
            }
            return (404, [:], Data())
        }
        let cfg = CutStormConfig(
            baseURL: try #require(URL(string: "https://\(host)")),
            allowedHosts: [host]
        )
        let client = URLSessionCutStormClient(config: cfg, session: URLSession(configuration: StubURLProtocol.configuration))

        #expect(try await client.health().version == "2.1")
        #expect(try await client.listPresets().first?.id == "shorts")

        let payload = CutStormCreateProjectPayload(
            video: CutStormUploadFile(fieldName: "video", filename: "evil\"\r\nname.mp4", contentType: "video/mp4\r\nX-Inject: 1", data: Data([1, 2, 3])),
            tracks: [CutStormUploadFile(fieldName: "tracks", filename: "voice.mp3", contentType: "audio/mpeg", data: Data([4, 5]))],
            manifest: CutStormProjectManifest(name: "Test", audio: CutStormAudioMix(tracks: [CutStormAudioTrackSpec(role: .voice)]))
        )
        let multipart = try URLSessionCutStormClient.makeMultipartBody(boundary: "b1", payload: payload)
        let multipartText = String(decoding: multipart, as: UTF8.self)
        #expect(!multipartText.contains("\r\nX-Inject:"))
        #expect(!multipartText.contains("\nX-Inject:"))
        #expect(multipartText.contains("name=\"manifest\""))

        let created = try await client.createProject(payload)
        #expect(created.videoID == "clip_01")
        #expect(created.editorURL == "https://\(host)/?project=clip_01")

        let exported = try await client.export(request: CutStormExportRequest(videoID: "clip_01", format: .mp4))
        #expect(exported.jobID == "job_9")
        try await client.cancelExport(videoID: "clip_01")
        let downloaded = try await client.download(videoID: "clip_01", maxBytes: 1024)
        #expect(downloaded == Data("MP4!".utf8))
    }
}

@Suite("CutStorm REST controller and CLI contracts")
struct CutStormControllerAndCLITests {
    private func makeApp(client: MockCutStormClient, masterKey: String? = "master-secret") -> Application<RouterResponder<BasicRequestContext>> {
        let router = Router()
        router.add(middleware: RequestGuardMiddleware(bindHost: "127.0.0.1", bindPort: 8080, allowedOrigins: ["https://studio.example.com"]))
        router.add(middleware: APIKeyAuthenticator(
            apiKey: masterKey ?? "disabled-key",
            virtualKeys: [VirtualKey(key: "vk-secret", id: "vk-1")],
            telemetryKey: "tel-secret"
        ))
        CutStormController(
            client: client,
            masterKeyConfigured: masterKey != nil,
            allowedOrigins: ["https://studio.example.com"],
            loopbackPort: 8080
        ).add(to: router.group("/api/v1"))
        return Application(router: router)
    }

    @Test("Enforces master auth, origin allowlist, and rejects endpoint override keys before outbound calls")
    func enforcesControllerBoundaries() async throws {
        let mock = MockCutStormClient()
        let noKeyApp = makeApp(client: mock, masterKey: nil)
        try await noKeyApp.test(.router) { client in
            try await client.execute(uri: "/api/v1/adapters/cutstorm/status", method: .get) { res in
                #expect(res.status == .unauthorized)
                #expect(res.headers[.cacheControl] == "no-store")
            }
        }
        let app = makeApp(client: mock)
        try await app.test(.router) { client in
            try await client.execute(
                uri: "/api/v1/adapters/cutstorm/presets",
                method: .get,
                headers: [.authorization: "Bearer vk-secret"]
            ) { res in
                #expect(res.status == .forbidden)
            }
            try await client.execute(
                uri: "/api/v1/adapters/cutstorm/presets",
                method: .get,
                headers: [.authorization: "Bearer master-secret", .origin: "https://evil.example.com"]
            ) { res in
                #expect(res.status == .forbidden)
            }
            let overrideBody = ByteBuffer(string: #"{"baseURL":"http://169.254.169.254"}"#)
            try await client.execute(
                uri: "/api/v1/adapters/cutstorm/export",
                method: .post,
                headers: [.authorization: "Bearer master-secret", .contentType: "application/json"],
                body: overrideBody
            ) { res in
                #expect(res.status == .badRequest)
            }
            try await client.execute(
                uri: "/api/v1/adapters/cutstorm/download/bad%2F..id",
                method: .get,
                headers: [.authorization: "Bearer master-secret"]
            ) { res in
                #expect(res.status == .badRequest)
            }
        }
        #expect(await mock.totalCalls() == 0)
    }

    @Test("Handles status, presets, project creation, transcript update, export, cancel, and download")
    func handlesHappyPathRoutes() async throws {
        let mock = MockCutStormClient()
        let app = makeApp(client: mock)
        try await app.test(.router) { client in
            let auth: HTTPFields = [.authorization: "Bearer master-secret"]
            try await client.execute(uri: "/api/v1/adapters/cutstorm/status", method: .get, headers: auth) { res in
                #expect(res.status == .ok)
            }
            try await client.execute(uri: "/api/v1/adapters/cutstorm/presets", method: .get, headers: auth) { res in
                #expect(res.status == .ok)
            }
            let submission = CutStormProjectSubmission(
                manifest: CutStormManifestRequest(name: "Demo", preset: "shorts", trackFileCount: 0),
                video: .init(filename: "clip.mp4", contentType: "video/mp4", base64Data: Data([1, 2, 3]).base64EncodedString())
            )
            let jsonHeaders: HTTPFields = [.authorization: "Bearer master-secret", .contentType: "application/json"]
            let projectBody = ByteBuffer(bytes: try JSONEncoder().encode(submission))
            try await client.execute(uri: "/api/v1/adapters/cutstorm/projects", method: .post, headers: jsonHeaders, body: projectBody) { res in
                #expect(res.status == .created)
            }
            let transcriptBody = ByteBuffer(bytes: try JSONEncoder().encode(CutStormTranscriptUpdate(segments: [
                CutStormSegment(start: 0, end: 1, text: "hi", words: [CutStormWordTiming(start: 0, end: 1, text: "hi")])
            ])))
            try await client.execute(uri: "/api/v1/adapters/cutstorm/transcripts/vid-123", method: .put, headers: jsonHeaders, body: transcriptBody) { res in
                #expect(res.status == .ok)
            }
            let exportBody = ByteBuffer(bytes: try JSONEncoder().encode(CutStormExportRequest(videoID: "vid-123", format: .gif)))
            try await client.execute(uri: "/api/v1/adapters/cutstorm/export", method: .post, headers: jsonHeaders, body: exportBody) { res in
                #expect(res.status == .accepted)
            }
            try await client.execute(uri: "/api/v1/adapters/cutstorm/export/vid-123/cancel", method: .post, headers: jsonHeaders) { res in
                #expect(res.status == .ok)
            }
            try await client.execute(uri: "/api/v1/adapters/cutstorm/download/vid-123", method: .get, headers: auth) { res in
                #expect(res.status == .ok)
                #expect(res.headers[.cacheControl] == "no-store")
            }
        }
        #expect(await mock.totalCalls() == 7)
    }

    @Test("Parses CutStormCommand CLI options and resolves environment defaults")
    func parsesCLIOptions() throws {
        let cmd = try CutStormCommand.CreateProject.parse([
            "--server-url", "http://127.0.0.1:9000",
            "--allow-private-host",
            "--allowed-host", "cut.local",
            "--video", "clip.mp4",
            "--preset", "shorts",
            "--name", "Reel",
        ])
        let resolved = try cmd.endpoint.resolveConfig()
        #expect(resolved.baseURL.absoluteString == "http://127.0.0.1:9000")
        #expect(resolved.allowPrivateHost)
        #expect(resolved.allowedHosts.contains("cut.local"))
        #expect(cmd.preset == "shorts")
        #expect(cmd.name == "Reel")
    }
}

import ArgumentParser
import BasaltCore
import BasaltServer
import Foundation

public struct PublishCommand: AsyncParsableCommand {
    public static let configuration = CommandConfiguration(
        commandName: "publish",
        abstract: "Publish Basalt outputs through native publishing adapters",
        subcommands: [PostizSubcommand.self]
    )

    public init() {}
}

public struct PostizSubcommand: AsyncParsableCommand {
    public static let configuration = CommandConfiguration(
        commandName: "postiz",
        abstract: "Publish drafts, schedules, and media via Postiz Public API v1",
        subcommands: [
            Status.self,
            Integrations.self,
            Upload.self,
            Post.self,
            Reconcile.self,
        ]
    )

    public init() {}
}

public enum PostizCLIModeOption: String, ExpressibleByArgument, Sendable {
    case draft
    case schedule
    case now
}

public struct PostizCLIConnectionOptions: ParsableArguments, Sendable {
    @Option(name: .long, help: "Local Basalt server base URL (e.g. http://127.0.0.1:8080)")
    public var server: String = "http://127.0.0.1:8080"

    @Option(name: .customLong("api-key"), help: "Basalt server master API key (defaults to BASALT_API_KEY)")
    public var apiKey: String?

    @Flag(name: .long, help: "Emit machine-readable JSON output")
    public var json: Bool = false

    public init() {}

    func resolvedAPIKey() throws -> String {
        let candidate = apiKey ?? BasaltEnvironment.live.apiKey
        guard let candidate, !candidate.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            throw ValidationError("Master API key required via --api-key or BASALT_API_KEY.")
        }
        return candidate.trimmingCharacters(in: .whitespacesAndNewlines)
    }

    func request(path: String, method: String = "GET", body: Data? = nil) throws -> URLRequest {
        let base = try PostizEndpointPolicy.validatePinnedBaseURL(server)
        let token = try resolvedAPIKey()
        let clean = path.hasPrefix("/") ? String(path.dropFirst()) : path
        var req = URLRequest(url: base.appending(path: clean))
        req.httpMethod = method
        req.httpBody = body
        req.cachePolicy = .reloadIgnoringLocalCacheData
        req.timeoutInterval = 30
        req.setValue("Bearer \(token)", forHTTPHeaderField: "Authorization")
        req.setValue("no-store", forHTTPHeaderField: "Cache-Control")
        if body != nil { req.setValue("application/json", forHTTPHeaderField: "Content-Type") }
        return req
    }

    func send(path: String, method: String = "GET", body: Data? = nil) async throws -> Data {
        let req = try request(path: path, method: method, body: body)
        let config = URLSessionConfiguration.ephemeral
        config.urlCache = nil
        config.httpCookieStorage = nil
        let session = URLSession(configuration: config)
        defer { session.finishTasksAndInvalidate() }
        let (data, response) = try await session.data(for: req, delegate: NoRedirects())
        guard let http = response as? HTTPURLResponse else {
            throw ValidationError("Non-HTTP response from Basalt server.")
        }
        guard (200 ... 299).contains(http.statusCode) else {
            let redacted = PostizPayloadBuilder.redactErrorMessage(String(decoding: data.prefix(256), as: UTF8.self))
            throw ValidationError("Basalt server rejected request with HTTP \(http.statusCode): \(redacted)")
        }
        return data
    }
}

public enum PostizCLIBinding {
    public struct PostInput: Sendable, Equatable {
        public let integrationIDs: [String]
        public let text: String
        public let modeOption: PostizCLIModeOption
        public let scheduledAt: String?
        public let confirmSchedule: Bool
        public let confirmImmediate: Bool

        public init(
            integrationIDs: [String],
            text: String,
            modeOption: PostizCLIModeOption = .draft,
            scheduledAt: String? = nil,
            confirmSchedule: Bool = false,
            confirmImmediate: Bool = false
        ) {
            self.integrationIDs = integrationIDs
            self.text = text
            self.modeOption = modeOption
            self.scheduledAt = scheduledAt
            self.confirmSchedule = confirmSchedule
            self.confirmImmediate = confirmImmediate
        }
    }

    public static func buildRequest(
        input: PostInput,
        options: PostizPublishOptions,
        idempotencyKey: String? = nil,
        pinnedBaseURL: URL = PostizEndpointPolicy.cloudDefaultURL
    ) throws(PostizError) -> PostizPublishRequest {
        let mode: PostizPublishMode
        switch input.modeOption {
        case .draft:
            mode = .draft
        case .schedule:
            guard let scheduledAt = input.scheduledAt, !scheduledAt.isEmpty else {
                throw .invalidRequest(reason: "--at <ISO8601> is required with --mode schedule")
            }
            _ = try PostizPayloadBuilder.validateISO8601(scheduledAt)
            mode = .schedule(scheduledAtISO8601: scheduledAt)
        case .now:
            mode = .now
        }
        var draftReq = PostizPublishRequest(
            integrationIDs: input.integrationIDs,
            text: input.text,
            mode: mode,
            options: options
        )
        draftReq.idempotencyKey = idempotencyKey
        let prepared = try PostizPayloadBuilder.prepare(draftReq, pinnedBaseURL: pinnedBaseURL)
        if !options.dryRun {
            switch mode {
            case .draft:
                break
            case .schedule:
                guard input.confirmSchedule else { throw .authorizationRequired(mode: "schedule") }
                draftReq.authorization = PostizAuthorizationProof(
                    confirmed: true,
                    authorizationDigest: prepared.authorizationDigest
                )
            case .now:
                guard input.confirmImmediate else { throw .authorizationRequired(mode: "now") }
                draftReq.authorization = PostizAuthorizationProof(
                    confirmed: true,
                    authorizationDigest: prepared.authorizationDigest
                )
            }
        }
        return draftReq
    }
}

extension PostizSubcommand {
    public struct Status: AsyncParsableCommand {
        public static let configuration = CommandConfiguration(commandName: "status", abstract: "Check redacted Postiz adapter status")
        @OptionGroup public var connection: PostizCLIConnectionOptions
        public init() {}

        public mutating func run() async throws {
            let data = try await connection.send(path: "/api/v1/publish/postiz/status")
            print(String(decoding: data, as: UTF8.self))
        }
    }

    public struct Integrations: AsyncParsableCommand {
        public static let configuration = CommandConfiguration(commandName: "integrations", abstract: "List connected Postiz integrations")
        @OptionGroup public var connection: PostizCLIConnectionOptions
        public init() {}

        public mutating func run() async throws {
            let data = try await connection.send(path: "/api/v1/publish/postiz/integrations")
            print(String(decoding: data, as: UTF8.self))
        }
    }

    public struct Upload: AsyncParsableCommand {
        public static let configuration = CommandConfiguration(commandName: "upload", abstract: "Upload a server-authorized media artifact to Postiz")
        @OptionGroup public var connection: PostizCLIConnectionOptions
        @Option(name: .customLong("artifact-id"), help: "Server-managed media artifact UUID")
        public var artifactID: String
        @Option(name: .customLong("content-type"), help: "Expected media MIME type (e.g. image/png, video/mp4)")
        public var contentType: String
        @Option(name: .long, help: "Optional alt text")
        public var alt: String?
        public init() {}

        public mutating func run() async throws {
            let payload = PostizMediaArtifactUploadRequest(
                artifactID: artifactID,
                expectedContentType: contentType,
                alt: alt
            )
            let body = try JSONEncoder().encode(payload)
            let data = try await connection.send(path: "/api/v1/publish/postiz/media", method: "POST", body: body)
            print(String(decoding: data, as: UTF8.self))
        }
    }

    public struct Post: AsyncParsableCommand {
        public static let configuration = CommandConfiguration(commandName: "post", abstract: "Create a Postiz draft (default), schedule, or immediate post")
        @OptionGroup public var connection: PostizCLIConnectionOptions
        @Option(name: .long, help: "Target integration ID (repeatable)")
        public var integration: [String] = []
        @Option(name: .long, help: "Post text content")
        public var text: String
        @Option(name: .long, help: "Publish mode: draft (default), schedule, or now")
        public var mode: PostizCLIModeOption = .draft
        @Option(name: .long, help: "ISO-8601 schedule timestamp for --mode schedule")
        public var at: String?
        @Flag(name: .customLong("confirm-schedule"), help: "Explicitly authorize scheduled publication")
        public var confirmSchedule: Bool = false
        @Flag(name: .customLong("confirm-immediate"), help: "Explicitly authorize immediate publication")
        public var confirmImmediate: Bool = false
        @Flag(name: .customLong("dry-run"), help: "Preview payload locally with zero outbound calls")
        public var dryRun: Bool = false
        @Flag(name: .long, help: "Split long text into thread segments")
        public var thread: Bool = false
        @Flag(name: .long, help: "Disable <think> and control-token stripping")
        public var raw: Bool = false
        @Option(name: .customLong("idempotency-key"), help: "Explicit idempotency key")
        public var idempotencyKey: String?
        public init() {}

        public mutating func run() async throws {
            let options = PostizPublishOptions(
                stripReasoning: !raw,
                splitThread: thread,
                dryRun: dryRun
            )
            let input = PostizCLIBinding.PostInput(
                integrationIDs: integration,
                text: text,
                modeOption: mode,
                scheduledAt: at,
                confirmSchedule: confirmSchedule,
                confirmImmediate: confirmImmediate
            )
            let request = try PostizCLIBinding.buildRequest(input: input, options: options, idempotencyKey: idempotencyKey)
            if dryRun {
                let preview = try PostizPayloadBuilder.buildDryRunPreview(
                    request: request,
                    pinnedBaseURL: PostizEndpointPolicy.cloudDefaultURL
                )
                let encoder = JSONEncoder()
                encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
                print(String(decoding: try encoder.encode(preview), as: UTF8.self))
                return
            }
            let body = try JSONEncoder().encode(request)
            let data = try await connection.send(path: "/api/v1/publish/postiz/posts", method: "POST", body: body)
            print(String(decoding: data, as: UTF8.self))
        }
    }

    public struct Reconcile: AsyncParsableCommand {
        public static let configuration = CommandConfiguration(commandName: "reconcile", abstract: "Reconcile an unresolved reservation via read-only GET /posts")
        @OptionGroup public var connection: PostizCLIConnectionOptions
        @Argument(help: "Reservation identifier")
        public var reservationID: String
        public init() {}

        public mutating func run() async throws {
            let safeID = reservationID.addingPercentEncoding(withAllowedCharacters: .urlPathAllowed) ?? reservationID
            let data = try await connection.send(
                path: "/api/v1/publish/postiz/reconcile/\(safeID)",
                method: "POST",
                body: Data("{}".utf8)
            )
            print(String(decoding: data, as: UTF8.self))
        }
    }
}

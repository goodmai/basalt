import BasaltCore
import Foundation

public struct PostizMCPConfig: Sendable, Equatable {
    public let enabled: Bool
    public let allowImmediatePublish: Bool
    public let principalID: String
    public let serverSessionID: String

    public init(
        enabled: Bool = false,
        allowImmediatePublish: Bool = false,
        principalID: String = "mcp",
        serverSessionID: String = "mcp-default"
    ) {
        self.enabled = enabled
        self.allowImmediatePublish = allowImmediatePublish
        self.principalID = principalID
        self.serverSessionID = serverSessionID
    }
}

package enum PostizMCPTool: String, CaseIterable, Sendable {
    case status = "postiz_status"
    case listChannels = "postiz_list_channels"
    case createDraft = "postiz_create_draft"
    case schedulePost = "postiz_schedule_post"
    case publishNow = "postiz_publish_now"
    case listPosts = "postiz_list_posts"
    case reconcile = "postiz_reconcile"
}

package struct PostizMCPDispatcher: Sendable {
    public let client: PostizClientActor
    public let config: PostizMCPConfig

    public init(client: PostizClientActor, config: PostizMCPConfig = PostizMCPConfig()) {
        self.client = client
        self.config = config
    }

    func descriptors() -> [MCPToolDescriptor] {
        Self.descriptors(config: config)
    }

    private static let emptyObjectSchema = AnyCodable(["type": "object", "properties": [String: Any]()])

    static func descriptors(config: PostizMCPConfig) -> [MCPToolDescriptor] {
        guard config.enabled else { return [] }
        var tools: [MCPToolDescriptor] = [
            MCPToolDescriptor(
                name: PostizMCPTool.status.rawValue,
                description: "Returns redacted Postiz adapter status and configuration readiness.",
                inputSchema: emptyObjectSchema
            ),
            MCPToolDescriptor(
                name: PostizMCPTool.listChannels.rawValue,
                description: "Lists connected Postiz publishing integrations.",
                inputSchema: emptyObjectSchema
            ),
            MCPToolDescriptor(
                name: PostizMCPTool.createDraft.rawValue,
                description: "Creates a Postiz draft post (never publishes immediately).",
                inputSchema: publishSchema(requireSchedule: false, requireConfirm: false)
            ),
            MCPToolDescriptor(
                name: PostizMCPTool.schedulePost.rawValue,
                description: "Schedules a Postiz post with explicit schedule confirmation and bound digest.",
                inputSchema: publishSchema(requireSchedule: true, requireConfirm: true)
            ),
            MCPToolDescriptor(
                name: PostizMCPTool.listPosts.rawValue,
                description: "Lists Postiz posts for inspection or reconciliation.",
                inputSchema: ResearchTool.object([
                    "startDate": ["type": "string", "description": "Optional UTC ISO-8601 start timestamp (defaults to 30 days before endDate or current UTC time)"],
                    "endDate": ["type": "string", "description": "Optional UTC ISO-8601 end timestamp (defaults to current UTC time)"],
                ], required: [])
            ),
            MCPToolDescriptor(
                name: PostizMCPTool.reconcile.rawValue,
                description: "Reconciles an unresolved Postiz reservation via read-only GET /posts.",
                inputSchema: ResearchTool.object([
                    "reservationId": ["type": "string", "description": "Reservation identifier to reconcile"],
                ], required: ["reservationId"])
            ),
        ]
        if config.allowImmediatePublish {
            tools.append(
                MCPToolDescriptor(
                    name: PostizMCPTool.publishNow.rawValue,
                    description: "Publishes immediately to Postiz when immediate MCP publish is enabled and confirmed.",
                    inputSchema: publishSchema(requireSchedule: false, requireConfirm: true)
                )
            )
        }
        return tools
    }

    func call(name: String, args: [String: Any]?) async throws(MCPFailure) -> ToolResult {
        guard let tool = PostizMCPTool(rawValue: name) else {
            throw .methodNotFound("Unknown tool: \(name)")
        }
        guard config.enabled else {
            throw .methodNotFound("Postiz publishing tools are disabled: start serve with --enable-publish-tools")
        }
        switch tool {
        case .status:
            return .json(await client.status())
        case .listChannels:
            return try await runClient { () throws(PostizError) in try await client.listIntegrations() }
        case .createDraft:
            return try await handlePublish(mode: .draft, args: args)
        case .schedulePost:
            let at = try requiredString("scheduledAt", in: args)
            return try await handlePublish(mode: .schedule(scheduledAtISO8601: at), args: args)
        case .publishNow:
            guard config.allowImmediatePublish else {
                throw .invalidParams(PostizError.immediateMCPPublishDisabled.redactedCode)
            }
            return try await handlePublish(mode: .now, args: args)
        case .listPosts:
            let start = args?["startDate"] as? String
            let end = args?["endDate"] as? String
            return try await runClient { () throws(PostizError) in try await client.listPosts(startDate: start, endDate: end) }
        case .reconcile:
            let reservationID = try requiredString("reservationId", in: args)
            return try await runClient { () throws(PostizError) in
                try await client.reconcile(
                    reservationID: reservationID,
                    principalID: config.principalID,
                    serverSessionID: config.serverSessionID
                )
            }
        }
    }

    private func handlePublish(mode: PostizPublishMode, args: [String: Any]?) async throws(MCPFailure) -> ToolResult {
        if let rawMode = args?["mode"] as? String, rawMode.lowercased() == "now", !config.allowImmediatePublish {
            throw .invalidParams(PostizError.immediateMCPPublishDisabled.redactedCode)
        }
        if args?["baseURL"] != nil || args?["base_url"] != nil || args?["endpoint"] != nil {
            throw .invalidParams("provider base URL is pinned at setup and cannot be overridden")
        }
        let text = try requiredString("text", in: args)
        guard let integrations = args?["integrationIDs"] as? [String], !integrations.isEmpty else {
            throw .invalidParams("integrationIDs must be a non-empty array of strings")
        }
        var options = PostizPublishOptions()
        options.stripReasoning = (args?["stripReasoning"] as? Bool) ?? true
        options.splitThread = (args?["splitThread"] as? Bool) ?? false
        options.dryRun = (args?["dryRun"] as? Bool) ?? false
        if let rawSettings = args?["providerSettings"] as? [String: Any] {
            guard JSONSerialization.isValidJSONObject(rawSettings),
                  let data = try? JSONSerialization.data(withJSONObject: rawSettings),
                  let decoded = try? JSONDecoder().decode([String: PostizProviderSettings].self, from: data) else {
                throw .invalidParams("invalid providerSettings")
            }
            options.providerSettings = decoded
        }
        var request = PostizPublishRequest(
            integrationIDs: integrations,
            text: text,
            mode: mode,
            authorization: parseAuthorization(mode: mode, args: args),
            options: options
        )
        request.accountID = config.principalID
        request.serverSessionID = config.serverSessionID
        request.idempotencyKey = args?["idempotencyKey"] as? String
        return try await runClient { () throws(PostizError) in try await client.publish(request) }
    }

    private func parseAuthorization(mode: PostizPublishMode, args: [String: Any]?) -> PostizAuthorizationProof? {
        guard mode.requiresExplicitAuthorization else { return nil }
        let confirmed: Bool
        switch mode {
        case .schedule: confirmed = (args?["confirmSchedule"] as? Bool) ?? false
        case .now: confirmed = (args?["confirmImmediate"] as? Bool) ?? false
        case .draft: confirmed = false
        }
        guard let digest = args?["authorizationDigest"] as? String, !digest.isEmpty else { return nil }
        return PostizAuthorizationProof(confirmed: confirmed, authorizationDigest: digest)
    }

    private func requiredString(_ key: String, in args: [String: Any]?) throws(MCPFailure) -> String {
        guard let value = args?[key] as? String,
              !value.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            throw .invalidParams("Missing required string argument: \(key)")
        }
        return value
    }

    private func runClient<T: Encodable>(_ body: () async throws(PostizError) -> T) async throws(MCPFailure) -> ToolResult {
        do throws(PostizError) {
            return .json(try await body())
        } catch {
            throw .invalidParams(error.redactedCode)
        }
    }

    private static func publishSchema(requireSchedule: Bool, requireConfirm: Bool) -> AnyCodable {
        var props: [String: Any] = [
            "integrationIDs": ["type": "array", "items": ["type": "string"], "description": "Target Postiz integration IDs"],
            "text": ["type": "string", "description": "Post content text"],
            "stripReasoning": ["type": "boolean", "description": "Strip <think> blocks and control tokens (default: true)"],
            "splitThread": ["type": "boolean", "description": "Split long text into thread segments"],
            "dryRun": ["type": "boolean", "description": "Preview only with zero outbound calls"],
            "idempotencyKey": ["type": "string", "description": "Optional deterministic idempotency key"],
            "providerSettings": ["type": "object", "description": "Per-integration provider settings including real platform __type"],
        ]
        var required = ["integrationIDs", "text"]
        if requireSchedule {
            props["scheduledAt"] = ["type": "string", "description": "ISO-8601 schedule timestamp"]
            props["confirmSchedule"] = ["type": "boolean", "description": "Explicit schedule confirmation"]
            required.append(contentsOf: ["scheduledAt", "confirmSchedule"])
        }
        if requireConfirm {
            if !requireSchedule {
                props["confirmImmediate"] = ["type": "boolean", "description": "Explicit immediate publish confirmation"]
                required.append("confirmImmediate")
            }
            props["authorizationDigest"] = ["type": "string", "description": "Bound SHA-256 authorization digest"]
            required.append("authorizationDigest")
        }
        return ResearchTool.object(props, required: required)
    }
}

extension MCPServer {
    static func postizToolDescriptors(config: PostizMCPConfig) -> [MCPToolDescriptor] {
        PostizMCPDispatcher.descriptors(config: config)
    }

    func dispatchPostizTool(
        _ name: String,
        args: [String: Any]?,
        dispatcher: PostizMCPDispatcher
    ) async throws(MCPFailure) -> ToolResult {
        try await dispatcher.call(name: name, args: args)
    }
}

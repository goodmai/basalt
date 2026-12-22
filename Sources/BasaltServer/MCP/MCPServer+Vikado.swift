import BasaltCore
import Foundation

public enum MCPVikadoToolName: String, Sendable, Equatable, CaseIterable {
    case vikadoStatus = "vikado_status"
    case vikadoBuildProject = "vikado_build_project"
    case vikadoRenderMP4 = "vikado_render_mp4"
}

package struct MCPVikadoHandler: Sendable {
    package let enabled: Bool
    package let client: VikadoClientActor?
    package let defaultAccountID: String
    package let defaultSessionID: String

    package init(
        enabled: Bool = false,
        client: VikadoClientActor? = nil,
        defaultAccountID: String = "mcp-master",
        defaultSessionID: String = "mcp-session"
    ) {
        self.enabled = enabled
        self.client = client
        self.defaultAccountID = defaultAccountID
        self.defaultSessionID = defaultSessionID
    }

    static func descriptors(enabled: Bool) -> [MCPToolDescriptor] {
        guard enabled else { return [] }
        return [
            MCPToolCatalog.vikadoStatus,
            MCPToolCatalog.vikadoBuildProject,
            MCPToolCatalog.vikadoRenderMP4,
        ]
    }

    func dispatch(name: String, arguments: [String: Any]?) async throws(MCPFailure) -> ToolResult {
        guard let tool = MCPVikadoToolName(rawValue: name) else {
            throw .methodNotFound("Unknown Vikado MCP tool: \(name)")
        }
        guard enabled else {
            throw .methodNotFound("Tool '\(name)' requires --enable-media-adapter-tools")
        }
        switch tool {
        case .vikadoStatus:
            return try await runStatus()
        case .vikadoBuildProject:
            return try runBuildProject(arguments)
        case .vikadoRenderMP4:
            return try await runRenderMP4(arguments)
        }
    }

    private func runStatus() async throws(MCPFailure) -> ToolResult {
        guard let client else {
            throw .internalError("Vikado adapter client is not configured")
        }
        return .json(await client.checkStatus())
    }

    private func runBuildProject(_ args: [String: Any]?) throws(MCPFailure) -> ToolResult {
        let request = try decodeRequest(VikadoProjectExportRequest.self, args: args)
        do throws(VikadoError) {
            let document = try VikadoProjectBuilder.buildProject(
                id: request.id,
                name: request.name,
                preset: request.preset,
                quality: request.quality,
                assets: request.assets,
                srtContent: request.srtContent
            )
            let bytes = try VikadoProjectBuilder.exportLocalProjectJSON(document)
            let result = VikadoProjectExportResponse(
                schemaVersion: document.schemaVersion,
                sha256Hex: CanonicalManifestDigest.sha256Hex(of: bytes),
                byteCount: bytes.count,
                projectJSON: String(decoding: bytes, as: UTF8.self)
            )
            return .json(result)
        } catch {
            throw .invalidParams(error.localizedDescription)
        }
    }

    private func runRenderMP4(_ args: [String: Any]?) async throws(MCPFailure) -> ToolResult {
        guard let client else {
            throw .internalError("Vikado adapter client is not configured")
        }
        let submission = try decodeRequest(VikadoRenderSubmissionRequest.self, args: args)
        var uploads: [VikadoUploadAsset] = []
        for item in submission.assets {
            guard let data = Data(base64Encoded: item.base64Data) else {
                throw .invalidParams("Invalid base64 asset data for '\(item.assetID)'")
            }
            uploads.append(VikadoUploadAsset(
                assetID: item.assetID,
                filename: item.filename,
                contentType: item.contentType ?? "application/octet-stream",
                data: data,
                expectedSHA256: item.expectedSHA256,
                expectedStoredName: item.expectedStoredName
            ))
        }
        let owner = VikadoJobOwner(
            accountID: defaultAccountID,
            sessionID: submission.sessionID ?? defaultSessionID,
            requestID: submission.requestID ?? UUID().uuidString
        )
        do throws(VikadoError) {
            let summary = try await client.submitRender(project: submission.project, assets: uploads, owner: owner)
            return .json(summary)
        } catch {
            throw .invalidParams(error.localizedDescription)
        }
    }

    private func decodeRequest<T: Decodable>(_ type: T.Type, args: [String: Any]?) throws(MCPFailure) -> T {
        let obj = args ?? [:]
        guard JSONSerialization.isValidJSONObject(obj),
              let data = try? JSONSerialization.data(withJSONObject: obj),
              let decoded = try? JSONDecoder().decode(T.self, from: data) else {
            throw .invalidParams("Invalid JSON arguments for \(T.self)")
        }
        return decoded
    }
}

extension MCPServer {
    func vikadoToolDescriptors(enableMediaAdapterTools: Bool = false) -> [MCPToolDescriptor] {
        MCPVikadoHandler.descriptors(enabled: enableMediaAdapterTools)
    }

    func runVikadoTool(
        name: String,
        args: [String: Any]?,
        enableMediaAdapterTools: Bool = false,
        client: VikadoClientActor? = nil
    ) async throws(MCPFailure) -> ToolResult {
        let handler = MCPVikadoHandler(enabled: enableMediaAdapterTools, client: client)
        return try await handler.dispatch(name: name, arguments: args)
    }
}

extension MCPToolCatalog {
    static let vikadoStatus = MCPToolDescriptor(
        name: MCPVikadoToolName.vikadoStatus.rawValue,
        description: "Check redacted reachability and exact version/schema compatibility of the configured Vikado render server (opt-in via --enable-media-adapter-tools).",
        inputSchema: ResearchTool.object([:], required: [])
    )

    static let vikadoBuildProject = MCPToolDescriptor(
        name: MCPVikadoToolName.vikadoBuildProject.rawValue,
        description: "Build and locally export a canonical Vikado v1 multi-track project JSON without making any outbound network call.",
        inputSchema: ResearchTool.object([
            "id": ["type": "string", "description": "Unique project identifier"],
            "name": ["type": "string", "description": "Human-readable project name"],
            "preset": ["type": "string", "enum": VikadoRenderPreset.allCases.map(\.rawValue)],
            "quality": ["type": "string", "enum": VikadoRenderQuality.allCases.map(\.rawValue)],
            "assets": ["type": "array", "description": "Content-addressed asset references"],
            "srtContent": ["type": "string", "description": "Optional SRT subtitle text"],
        ], required: ["id", "name", "assets"])
    )

    static let vikadoRenderMP4 = MCPToolDescriptor(
        name: MCPVikadoToolName.vikadoRenderMP4.rawValue,
        description: "Submit a Vikado v1 render job with verified upload integrity and owner-bound cancellation semantics (opt-in via --enable-media-adapter-tools).",
        inputSchema: ResearchTool.object([
            "project": ["type": "object", "description": "Canonical VikadoProjectDocument v1 payload"],
            "assets": ["type": "array", "description": "Base64-encoded media uploads"],
            "requestID": ["type": "string", "description": "Caller idempotency request ID"],
            "sessionID": ["type": "string", "description": "Initiating owner session ID"],
        ], required: ["project", "assets"])
    )
}

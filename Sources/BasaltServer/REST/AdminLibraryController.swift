import BasaltCore
import Foundation
import HTTPTypes
import Hummingbird
import NIOCore

package struct AdminLibraryController: Sendable {
    static let maxBodyBytes = 256 * 1024

    struct EnqueueDownloadRequest: Decodable {
        let source: String?
        let repoId: String
        let mirrorURL: String?
        let selectedFiles: [String]?
        let destinationPath: String?
        let totalBytes: Int64?

        enum CodingKeys: String, CodingKey {
            case source
            case repoId = "repo_id"
            case mirrorURL = "mirror_url"
            case selectedFiles = "selected_files"
            case destinationPath = "destination_path"
            case totalBytes = "total_bytes"
        }
    }

    let queue: DownloadQueueStore
    let settings: AtomicServerSettingsStore
    let ollamaRoot: URL?
    let lmStudioRoot: URL?

    package init(
        queue: DownloadQueueStore = DownloadQueueStore(),
        settings: AtomicServerSettingsStore = AtomicServerSettingsStore(),
        ollamaRoot: URL? = nil,
        lmStudioRoot: URL? = nil
    ) {
        self.queue = queue
        self.settings = settings
        self.ollamaRoot = ollamaRoot
        self.lmStudioRoot = lmStudioRoot
    }

    package func add(to router: Router<BasicRequestContext>) {
        addRoutes(to: router.group("/admin/api"))
    }

    package func addRoutes(to admin: RouterGroup<BasicRequestContext>) {
        admin.get("/downloads", use: listDownloads)
        admin.post("/downloads", use: enqueueDownload)
        admin.post("/downloads/{id}/pause", use: pauseDownload)
        admin.post("/downloads/{id}/resume", use: resumeDownload)
        admin.delete("/downloads/{id}", use: deleteDownload)
        admin.get("/library/discover", use: discoverLibrary)
        admin.post("/reload", use: reloadLibrary)
        admin.get("/runtime-settings", use: getSettings)
        admin.post("/settings", use: updateSettings)
    }

    @Sendable
    func listDownloads(request: Request, context: BasicRequestContext) async throws -> Response {
        let jobs = await queue.jobs
        return Self.encodeJSON(jobs)
    }

    @Sendable
    func enqueueDownload(request: Request, context: BasicRequestContext) async throws -> Response {
        guard request.headers[.contentType]?.lowercased().contains("application/json") == true else {
            return ProviderErrorResponse.response(status: .unsupportedMediaType, message: "Content-Type must be application/json.", shape: .openAI)
        }
        let data = Data(try await request.body.collect(upTo: Self.maxBodyBytes).readableBytesView)
        guard let dto = try? JSONDecoder().decode(EnqueueDownloadRequest.self, from: data) else {
            return ProviderErrorResponse.response(status: .badRequest, message: "Invalid download enqueue JSON payload.", shape: .openAI)
        }
        guard let source = ModelRegistrySource(parsing: dto.source ?? "hf"), source != .local else {
            return ProviderErrorResponse.response(status: .badRequest, message: "source must be 'hf' or 'ms'", shape: .openAI)
        }
        do {
            try HubMirrorConfig.validateRepoId(dto.repoId)
            if let mirror = dto.mirrorURL, !mirror.isEmpty {
                try HubMirrorConfig.validateBaseURL(mirror)
            }
            for file in dto.selectedFiles ?? [] {
                try HubMirrorConfig.validateRelativePath(file)
            }
        } catch {
            return ProviderErrorResponse.response(status: .badRequest, message: error.localizedDescription, shape: .openAI)
        }
        let destination: String
        if let rawDest = dto.destinationPath, !rawDest.isEmpty {
            guard let resolvedDest = Self.validatedDestinationPath(rawDest) else {
                return ProviderErrorResponse.response(status: .badRequest, message: "destination_path must reside inside model cache root.", shape: .openAI)
            }
            destination = resolvedDest
        } else {
            destination = ModelCache.cacheDir(for: dto.repoId).path
        }
        var job = DownloadJobItem(
            source: source,
            repoId: dto.repoId,
            destinationPath: destination,
            mirrorURL: dto.mirrorURL,
            selectedFiles: dto.selectedFiles ?? []
        )
        job.totalBytes = max(0, dto.totalBytes ?? 0)
        do {
            let saved = try await queue.enqueue(job)
            return Self.encodeJSON(saved, status: .created)
        } catch {
            return ProviderErrorResponse.response(status: .internalServerError, message: error.localizedDescription, shape: .openAI)
        }
    }

    @Sendable
    func pauseDownload(request: Request, context: BasicRequestContext) async throws -> Response {
        guard let id = context.parameters.get("id"), !id.isEmpty else {
            return ProviderErrorResponse.response(status: .badRequest, message: "Missing download id", shape: .openAI)
        }
        guard let job = try await queue.pause(id: id) else {
            return ProviderErrorResponse.response(status: .notFound, message: "Download job not found: \(id)", shape: .openAI)
        }
        return Self.encodeJSON(job)
    }

    @Sendable
    func resumeDownload(request: Request, context: BasicRequestContext) async throws -> Response {
        guard let id = context.parameters.get("id"), !id.isEmpty else {
            return ProviderErrorResponse.response(status: .badRequest, message: "Missing download id", shape: .openAI)
        }
        guard let job = try await queue.resume(id: id) else {
            return ProviderErrorResponse.response(status: .notFound, message: "Download job not found: \(id)", shape: .openAI)
        }
        return Self.encodeJSON(job)
    }

    @Sendable
    func deleteDownload(request: Request, context: BasicRequestContext) async throws -> Response {
        guard let id = context.parameters.get("id"), !id.isEmpty else {
            return ProviderErrorResponse.response(status: .badRequest, message: "Missing download id", shape: .openAI)
        }
        guard try await queue.remove(id: id) else {
            return ProviderErrorResponse.response(status: .notFound, message: "Download job not found: \(id)", shape: .openAI)
        }
        struct DeleteResponse: Encodable {
            let deleted: Bool
            let id: String
        }
        return Self.encodeJSON(DeleteResponse(deleted: true, id: id))
    }

    @Sendable
    func discoverLibrary(request: Request, context: BasicRequestContext) async throws -> Response {
        let current = await settings.current
        let includeOllama = Self.boolQuery(request, "include_ollama") ?? current.includeOllamaDiscovery
        let includeLMStudio = Self.boolQuery(request, "include_lmstudio") ?? current.includeLMStudioDiscovery
        let dirs = current.modelDirs.map { URL(fileURLWithPath: ($0 as NSString).expandingTildeInPath) }
        let report = LocalLibraryScanner.scanAll(
            modelDirs: dirs,
            includeOllama: includeOllama,
            includeLMStudio: includeLMStudio,
            ollamaRoot: ollamaRoot,
            lmStudioRoot: lmStudioRoot
        )
        return Self.encodeJSON(report)
    }

    @Sendable
    func reloadLibrary(request: Request, context: BasicRequestContext) async throws -> Response {
        let current = await settings.current
        let dirs = current.modelDirs.map { URL(fileURLWithPath: ($0 as NSString).expandingTildeInPath) }
        let report = LocalLibraryScanner.scanAll(
            modelDirs: dirs,
            includeOllama: current.includeOllamaDiscovery,
            includeLMStudio: current.includeLMStudioDiscovery,
            ollamaRoot: ollamaRoot,
            lmStudioRoot: lmStudioRoot
        )
        return Self.encodeJSON(report)
    }

    @Sendable
    func getSettings(request: Request, context: BasicRequestContext) async throws -> Response {
        Self.encodeJSON(await settings.current)
    }

    @Sendable
    func updateSettings(request: Request, context: BasicRequestContext) async throws -> Response {
        guard request.headers[.contentType]?.lowercased().contains("application/json") == true else {
            return ProviderErrorResponse.response(status: .unsupportedMediaType, message: "Content-Type must be application/json.", shape: .openAI)
        }
        let data = Data(try await request.body.collect(upTo: Self.maxBodyBytes).readableBytesView)
        guard let patch = try? JSONDecoder().decode(SettingsPatch.self, from: data) else {
            return ProviderErrorResponse.response(status: .badRequest, message: "Invalid settings JSON payload.", shape: .openAI)
        }
        do {
            let updated = try await settings.update(patch)
            return Self.encodeJSON(updated)
        } catch {
            return ProviderErrorResponse.response(status: .badRequest, message: error.localizedDescription, shape: .openAI)
        }
    }
}

package extension AdminLibraryController {
    static func validatedDestinationPath(_ rawPath: String) -> String? {
        let expanded = NSString(string: rawPath).expandingTildeInPath
        var probeURL = URL(fileURLWithPath: expanded).standardizedFileURL
        guard !PosixIO.isSymlink(path: probeURL.path) else { return nil }
        let cacheRoot = HubPathContainment.canonicalPath(ModelCache.root.path) ?? ModelCache.root.standardizedFileURL.path
        var trailing: [String] = []
        while !FileManager.default.fileExists(atPath: probeURL.path) {
            guard !PosixIO.isSymlink(path: probeURL.path) else { return nil }
            let path = probeURL.path
            if path == "/" || path.isEmpty { break }
            trailing.append(probeURL.lastPathComponent)
            probeURL.deleteLastPathComponent()
        }
        guard let canonicalBase = HubPathContainment.canonicalPath(probeURL.path) else { return nil }
        var resolved = URL(fileURLWithPath: canonicalBase)
        for component in trailing.reversed() {
            resolved.appendPathComponent(component, isDirectory: false)
        }
        let candidate = resolved.standardizedFileURL.path
        return VerifyPathPolicy.isContained(candidate, under: [cacheRoot]) ? candidate : nil
    }
}

private extension AdminLibraryController {
    static func boolQuery(_ request: Request, _ name: String) -> Bool? {
        guard let raw = request.uri.queryParameters.get(name)?.lowercased() else { return nil }
        if raw == "true" || raw == "1" { return true }
        if raw == "false" || raw == "0" { return false }
        return nil
    }

    static func encodeJSON<T: Encodable>(_ value: T, status: HTTPResponse.Status = .ok) -> Response {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        let data: Data
        do {
            data = try encoder.encode(value)
        } catch {
            return ProviderErrorResponse.response(
                status: .internalServerError,
                message: "Failed to encode response JSON: \(error.localizedDescription)",
                shape: .openAI
            )
        }
        return Response(
            status: status,
            headers: [.contentType: "application/json"],
            body: ResponseBody(byteBuffer: ByteBuffer(bytes: data))
        )
    }
}

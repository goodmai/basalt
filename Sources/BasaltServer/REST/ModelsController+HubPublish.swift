import BasaltCore
import Foundation
import HTTPTypes
import Hummingbird
import Synchronization

extension ModelsHubController {
    struct PublishBody: Decodable {
        var source: String
        var repo: String
        var `private`: Bool?
        var message: String?
        var stream: Bool?
    }

    @Sendable
    func publishModel(request: Request, context: BasicRequestContext) async throws -> Response {
        let buffer = try await request.body.collect(upTo: Self.bodyLimit)
        let data = Data(buffer.readableBytesView)
        guard let dto = try? JSONDecoder().decode(PublishBody.self, from: data),
              !dto.source.isEmpty, !dto.repo.isEmpty else {
            return ProviderErrorResponse.response(
                status: .badRequest,
                message: "Request body must include non-empty \"source\" and \"repo\" fields.",
                shape: .openAI
            )
        }
        guard let sourceRepoId = ModelsController.restModel(from: dto.source).repoId,
              let targetRepoId = ModelsController.restModel(from: dto.repo).repoId else {
            return ProviderErrorResponse.response(status: .badRequest, message: ModelsController.repoIdRequired, shape: .openAI)
        }
        guard let sourceDir = Self.resolveCachedSnapshot(for: sourceRepoId, in: operations.cacheRoot) else {
            return ProviderErrorResponse.response(
                status: .notFound,
                message: "\(sourceRepoId) is not in the local Hugging Face cache.",
                shape: .openAI
            )
        }
        let publishReq = HubPublishRequest(
            sourceId: sourceRepoId,
            repoId: targetRepoId,
            isPrivate: dto.private ?? false,
            commitMessage: dto.message ?? "Upload \(targetRepoId) via Basalt"
        )
        if dto.stream == false {
            return await publishJSON(sourceDir: sourceDir, req: publishReq)
        }
        return streamPublish(sourceDir: sourceDir, req: publishReq)
    }

    private func publishJSON(sourceDir: URL, req: HubPublishRequest) async -> Response {
        do {
            let result = try await operations.publish(sourceDir, req) { _, _, _ in }
            return Self.json([
                "repo": result.repoId,
                "url": result.url,
                "uploaded_files": result.uploadedFiles,
                "total_bytes": result.totalBytes,
                "status": "published",
            ])
        } catch {
            let msg = (error as? LocalizedError)?.errorDescription ?? error.localizedDescription
            return ProviderErrorResponse.response(status: .badGateway, message: msg, shape: .openAI)
        }
    }

    private func streamPublish(sourceDir: URL, req: HubPublishRequest) -> Response {
        let operations = operations
        return SSEStream.response { continuation in
            let throttle = Mutex(HubProgressThrottle())
            let encoder = JSONEncoder()
            do {
                let result = try await operations.publish(sourceDir, req) { file, done, total in
                    let nowNs = DispatchTime.now().uptimeNanoseconds
                    let telemetry = throttle.withLock { state in
                        state.record(file: file, done: done, total: total, at: nowNs)
                    }
                    if let telemetry,
                       let payload = try? encoder.encode(
                           ProgressEvent(
                               model: req.repoId,
                               done: telemetry.done,
                               total: telemetry.total,
                               bytesPerSecond: telemetry.bytesPerSecond,
                               etaSeconds: telemetry.etaSeconds
                           )
                       )
                    {
                        SSEStream.yieldEvent("progress", data: String(decoding: payload, as: UTF8.self), to: continuation)
                    }
                }
                guard !Task.isCancelled else { return }
                let doneObj: [String: Any] = [
                    "repo": result.repoId,
                    "url": result.url,
                    "uploaded_files": result.uploadedFiles,
                    "total_bytes": result.totalBytes,
                    "status": "published",
                ]
                let doneData = (try? JSONSerialization.data(withJSONObject: doneObj)) ?? Data()
                SSEStream.yieldEvent("done", data: String(decoding: doneData, as: UTF8.self), to: continuation)
            } catch {
                guard !SSEStream.isCancellation(error) else { return }
                let msg = (error as? LocalizedError)?.errorDescription ?? error.localizedDescription
                let errData = (try? JSONSerialization.data(withJSONObject: ["error": ["message": msg]])) ?? Data()
                SSEStream.yieldEvent("error", data: String(decoding: errData, as: UTF8.self), to: continuation)
            }
        }
    }

    static func resolveCachedSnapshot(for repoId: String, in cacheRoot: URL) -> URL? {
        let sanitized = repoId.replacingOccurrences(of: "/", with: "--")
        let modelRoot = cacheRoot.appending(path: "models--\(sanitized)")
        let refsMain = modelRoot.appending(path: "refs/main")
        if let hash = try? String(contentsOf: refsMain, encoding: .utf8).trimmingCharacters(in: .whitespacesAndNewlines),
           !hash.isEmpty
        {
            let snap = modelRoot.appending(path: "snapshots/\(hash)")
            if FileManager.default.fileExists(atPath: snap.appending(path: "config.json").path) {
                return snap
            }
        }
        let mainSnap = modelRoot.appending(path: "snapshots/main")
        if FileManager.default.fileExists(atPath: mainSnap.appending(path: "config.json").path) {
            return mainSnap
        }
        let snapsDir = modelRoot.appending(path: "snapshots")
        if let entries = try? FileManager.default.contentsOfDirectory(at: snapsDir, includingPropertiesForKeys: nil) {
            for entry in entries.sorted(by: { $0.lastPathComponent < $1.lastPathComponent }) {
                if FileManager.default.fileExists(atPath: entry.appending(path: "config.json").path) {
                    return entry
                }
            }
        }
        return nil
    }
}

extension ModelsHubController {
    @Sendable
    func searchHubModels(request: Request, context: BasicRequestContext) async throws -> Response {
        let filter: ModelFilterQuery
        do throws(ModelFilterValidationError) {
            filter = try ModelRESTFilterParser.parse(
                queryString: request.uri.query,
                defaultLimit: 12,
                maxLimit: 50
            )
        } catch {
            return ProviderErrorResponse.response(
                status: .badRequest,
                message: error.localizedDescription,
                shape: .openAI
            )
        }
        let ramBudget: Int64?
        if filter.fitsRAM {
            let resources = await SystemProfiler().detectResources()
            ramBudget = MemoryEvaluator.memoryBudget(resources).rawValue
        } else {
            ramBudget = nil
        }
        do {
            let items = try await fetchFilteredHubItems(filter: filter, ramBudget: ramBudget)
            let rows = items.map(Self.hubModelRow)
            return Self.json(["object": "list", "data": rows])
        } catch {
            let msg = (error as? LocalizedError)?.errorDescription ?? error.localizedDescription
            return ProviderErrorResponse.response(status: .badGateway, message: msg, shape: .openAI)
        }
    }

    private func fetchFilteredHubItems(filter: ModelFilterQuery, ramBudget: Int64?) async throws -> [HFModelInfo] {
        if let filteredSearch = operations.filteredSearch {
            return try await filteredSearch(filter, ramBudget)
        }
        let effectiveLimit = filter.limit ?? 12
        let fetchLimit = filter.needsClientSideFiltering
            ? min(max(effectiveLimit * 4, 50), 200)
            : effectiveLimit
        let raw = try await operations.search(filter.searchForPushdown ?? "", fetchLimit)
        return ModelFilterMatcher.filterAndSort(
            raw,
            by: filter,
            ramBudgetBytes: ramBudget,
            facets: \.facets
        )
    }

    private static func hubModelRow(_ item: HFModelInfo) -> [String: Any] {
        let facets = item.facets
        var row: [String: Any] = [
            "id": item.id,
            "downloads": item.downloads ?? 0,
            "likes": item.likes ?? 0,
            "quantization": item.quantization,
            "parameter_size": item.parameterSize,
        ]
        if !facets.author.isEmpty { row["author"] = facets.author }
        if let bits = facets.bitWidth { row["bits"] = bits }
        if let params = facets.parameterBillions { row["parameter_billions"] = params }
        if let active = facets.activeParameterBillions { row["active_parameter_billions"] = active }
        if let size = facets.sizeBytes { row["size_bytes"] = size }
        if let modified = facets.modifiedAt { row["modified_at"] = ModelsController.iso8601String(modified) }
        if let created = facets.createdAt { row["created_at"] = ModelsController.iso8601String(created) }
        if !facets.tags.isEmpty { row["tags"] = facets.tags }
        return row
    }
}

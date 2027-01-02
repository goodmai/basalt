import Foundation
import Hummingbird
import BasaltCore

// MARK: — Model Management Endpoints
//
// GET  /v1/models          — list locally cached HuggingFace models (OpenAI-compatible)
// GET  /v1/models/current  — currently loaded model + status
// POST /v1/models/load     — hot-swap the loaded model at runtime
//
// ── Claude Code integration ─────────────────────────────────────────────────
//
// Recommended setup (add to ~/.zshrc):
//
//   function basalt-claude() {
//     ANTHROPIC_BASE_URL=http://localhost:8080       \
//     ANTHROPIC_AUTH_TOKEN=local                    \
//     ANTHROPIC_DEFAULT_HAIKU_MODEL=mlx-community/gemma-4-e4b-it-4bit    \
//     ANTHROPIC_DEFAULT_SONNET_MODEL=mlx-community/Qwen3.5-4B-4bit       \
//     ANTHROPIC_DEFAULT_OPUS_MODEL=mlx-community/gemma-4-31b-it-4bit     \
//     claude "$@"
//   }
//
//   basalt-claude                   # sonnet alias → Qwen 4B
//   basalt-claude --model haiku     # haiku alias  → Gemma 4B (fastest)
//   basalt-claude --model opus      # opus alias   → Gemma 31B (strongest)
//
// Key: ANTHROPIC_AUTH_TOKEN avoids touching ANTHROPIC_API_KEY (different header).
//
// ── Model discovery ──────────────────────────────────────────────────────────
//
// Claude Code (v2.1.126+) queries GET /v1/models at startup and adds returned
// models to the /model picker — BUT only if the ID starts with "claude" or "anthropic".
//
// Strategy: /v1/models returns IDs with a "claude-local/" prefix so discovery
// works. The prefix is stripped when the ID arrives in a generate request, so
// switchModel resolves the actual HuggingFace repo ID.
//
//   claude-local/mlx-community--Qwen3.5-4B-4bit  →  mlx-community/Qwen3.5-4B-4bit
//
// Users can also pass HF IDs directly (e.g. via ANTHROPIC_MODEL) — the
// orchestrator handles both forms.

struct ModelsController: Sendable {

    let orchestrator: any ModelOrchestrating
    let defaultModelId: String
    var embeddingModels: [EmbeddingModelInfo] = []
    var cacheRoot: URL = ModelCache.root
    var ramBudgetProvider: (@Sendable () async -> Int64)? = nil

    @Sendable
    func listModels(request: Request, context: BasicRequestContext) async throws -> Response {
        let filter: ModelFilterQuery
        do throws(ModelFilterValidationError) {
            filter = try ModelRESTFilterParser.parse(queryString: request.uri.query)
        } catch {
            return makeErrorResponse(status: .badRequest, message: error.localizedDescription)
        }
        let isFiltered = ModelRESTFilterParser.hasAnyFilterParameter(queryString: request.uri.query)
        let loadedId = await orchestrator.currentModelId
        let rope = await orchestrator.ropeStatus
        let now = Int(Date().timeIntervalSince1970)
        let inventory = await loadCachedModelRows(loadedId: loadedId)
        let ramBudget = await resolveRAMBudgetIfNeeded(filter.fitsRAM)
        let entries = buildListEntries(
            inventory: inventory,
            filter: filter,
            isFiltered: isFiltered,
            ramBudget: ramBudget,
            context: ListRenderContext(loadedId: loadedId, rope: rope, now: now)
        )
        return makeJSONResponse(["object": "list", "data": entries])
    }

    private static func currentStorage(of owner: isolated any ModelOrchestrating) -> (id: String, bytes: Int64?) {
        let id = owner.currentModelId
        guard id.hasPrefix("/") || id.hasPrefix(".") else {
            return (id, owner.cachedModels().first { $0.id == id }?.sizeBytes)
        }
        let path = owner.modelPath
        guard !path.isEmpty, id == path || URL(fileURLWithPath: id, isDirectory: false).standardizedFileURL.path == path else {
            return (id, nil)
        }
        return (id, ModelCache.localModelSize(at: path))
    }

    private static func currentSnapshot(
        of owner: isolated any ModelOrchestrating
    ) async -> (HealthResponse, ModelRoPEStatus, (id: String, bytes: Int64?))? {
        for _ in 0 ..< 2 {
            let binding = owner.activeModelBinding()
            let health = await owner.healthSnapshot(modelId: nil)
            guard binding == owner.activeModelBinding() else { continue }
            let rope = await owner.ropeStatus
            guard binding == owner.activeModelBinding() else { continue }
            return (health, rope, currentStorage(of: owner))
        }
        return nil
    }

    @Sendable
    func currentModel(request: Request, context: BasicRequestContext) async throws -> Response {
        guard let (snapshot, rope, storage) = await Self.currentSnapshot(of: orchestrator) else {
            return makeErrorResponse(status: .serviceUnavailable, message: "The active model changed. Retry the request.")
        }
        let hfId = storage.id.isEmpty ? defaultModelId : storage.id

        var payload: [String: Any] = [
            "id":           claudeLocalId(from: hfId),
            "display_name": hfId,
            "object":       "model",
            "created":      Int(Date().timeIntervalSince1970),
            "owned_by":     "basalt",
            "is_ready":     snapshot.isReady,
            "status":       snapshot.status,
            "size_bytes":   storage.bytes ?? 0,
            "size_human":   storage.bytes.map(formatRAMBytes) ?? "unknown",
        ]
        Self.applyRoPEFields(rope, to: &payload)
        return makeJSONResponse(payload)
    }

    @Sendable
    func previewModel(request: Request, context: BasicRequestContext) async throws -> Response {
        if let name = request.uri.queryParameters.get("pipeline_preset") {
            return await previewPreset(String(name), memory: request.uri.queryParameters.get("pipeline_memory").map { String($0) } ?? PipelineMemory.auto.rawValue)
        }
        guard let raw = request.uri.queryParameters.get("model_id"), !raw.isEmpty else {
            return makeErrorResponse(status: .badRequest, message: "model_id is required, e.g. ?model_id=mlx-community/Qwen3-4B-4bit")
        }
        let modelId = hfRepoId(from: raw)
        guard Self.isRepoId(modelId) else {
            return makeErrorResponse(status: .badRequest, message: "model_id must be a Hugging Face repo id (org/name)")
        }
        let tokens = request.uri.queryParameters.get("context").flatMap { Int($0) }.map { min(max($0, 1), 1 << 20) } ?? 4096
        let pleOnDisk = request.uri.queryParameters.get("ple_on_disk").map { $0 == "true" || $0 == "1" } ?? false
        let evaluator = MemoryEvaluator(perLayerTableOnDisk: pleOnDisk)
        let empty = await evaluator.evaluate(modelId: modelId, contextLength: 0)
        let thousand = await evaluator.evaluate(modelId: modelId, contextLength: 1_000)
        let assessment = await evaluator.evaluate(modelId: modelId, contextLength: tokens)
        var body: [String: Any] = [
            "model_id": modelId,
            "cached": FileManager.default.fileExists(atPath: ModelCache.cacheDir(for: modelId).path),
            "context_tokens": tokens,
            "ple_on_disk": pleOnDisk,
            "weights_bytes": empty.requiredRAMBytes,
            "kv_bytes_per_1k_tokens": thousand.requiredRAMBytes - empty.requiredRAMBytes,
            "required_bytes": assessment.requiredRAMBytes,
            "available_bytes": assessment.availableRAMBytes,
            "total_bytes": assessment.totalPhysicalRAMBytes,
            "fits": assessment.fitsInMemory,
            "fit_level": String(describing: assessment.fitLevel),
            "max_context_tokens": assessment.maxContextBudgetTokens,
            "max_prompt_tokens": assessment.maxPromptBudgetTokens,
        ]
        body["warning"] = assessment.warning
        body["recommendation"] = assessment.recommendation
        return makeJSONResponse(body)
    }

    static func claudeLocalId(from hfId: String) -> String {
        ModelCache.claudeLocalId(from: hfId)
    }

    private func claudeLocalId(from hfId: String) -> String {
        Self.claudeLocalId(from: hfId)
    }

    /// Inverse of claudeLocalId — strips prefix and restores "/" separator.
    /// Also passes through plain HF IDs (those containing "/") unchanged.
    static func hfRepoId(from modelId: String) -> String {
        ModelCache.hfRepoId(from: modelId)
    }

    private func hfRepoId(from modelId: String) -> String {
        Self.hfRepoId(from: modelId)
    }

    static let repoIdRequired = "\"model\" must be a Hugging Face repo id (org/name). Local paths are accepted only by `basalt serve --model-path` and MCP."
    static let pathRejected = "\"model\" must be a model id, not a filesystem path."

    static func isRepoId(_ id: String) -> Bool {
        let parts = id.split(separator: "/", omittingEmptySubsequences: false)
        return parts.count == 2 && parts.allSatisfy(isRepoIdComponent)
    }

    private static func isRepoIdComponent(_ part: Substring) -> Bool {
        guard let first = part.first, first.isASCII, first.isLetter || first.isNumber, part.count <= 96,
              !part.contains("..") else { return false }
        return part.allSatisfy { $0.isASCII && ($0.isLetter || $0.isNumber || "-_.".contains($0)) }
    }

    static func publicMessage(for error: any Error) -> String {
        switch error as? BasaltError {
        case .modelNotFound?, .weightsCorrupted?, .modelNotCached?, .modelConfigurationInvalid?, .modelProbeFailed?:
            fputs("🔴 [REST] \(SecretRedactor.redact(error.localizedDescription))\n", stderr)
            return modelUnavailable
        case .outOfMemory?, .inferenceHardwareFailure?, .invalidRequestStructure?, .contextLengthExceeded?, .rateLimitExceeded?,
             .authenticationFailed?, .modelInferenceError?, .nonFiniteLogits?, .inferenceError?, .modelNotLoaded?,
             .modelSwitching?, .serverBusy?, .memoryPressure?, nil:
            return error.localizedDescription
        }
    }

    static let modelUnavailable = "The model could not be loaded; the server log has the details."
    static let generationFailed = "Generation stopped mid-stream; the server log has the cause."

    enum RESTModel: Equatable {
        case repoId(String)
        case alias
        case path

        var repoId: String? {
            if case .repoId(let id) = self { return id }
            return nil
        }
    }

    static func restModel(from raw: String) -> RESTModel {
        let id = hfRepoId(from: raw.trimmingCharacters(in: .whitespacesAndNewlines))
        if isRepoId(id) { return .repoId(id) }
        let isPath = id.hasPrefix("/") || id.hasPrefix(".") || id.hasPrefix("~") || id.contains("..")
        return isPath ? .path : .alias
    }

    // MARK: — Response helpers

    private func makeJSONResponse(_ body: [String: Any], status: HTTPResponse.Status = .ok) -> Response {
        let data = (try? JSONSerialization.data(withJSONObject: body)) ?? Data()
        var buf  = ByteBuffer()
        buf.writeBytes(data)
        return Response(status: status,
                        headers: [.contentType: "application/json"],
                        body: ResponseBody(byteBuffer: buf))
    }

    private func makeErrorResponse(status: HTTPResponse.Status, message: String) -> Response {
        ProviderErrorResponse.response(status: status, message: message, shape: .openAI)
    }
}

extension ModelsController {
    @Sendable
    func loadModel(request: Request, context: BasicRequestContext) async throws -> Response {
        let buffer = try await request.body.collect(upTo: 1 * 1024 * 1024)
        let data   = Data(buffer.readableBytesView)

        struct LoadRequest: Codable { let model: String }

        guard let dto = try? JSONDecoder().decode(LoadRequest.self, from: data),
              !dto.model.isEmpty else {
            return makeErrorResponse(status: .badRequest,
                                     message: "Request body must be JSON with a non-empty \"model\" field.")
        }

        guard let hfId = Self.restModel(from: dto.model).repoId else {
            fputs("🔴 [Models] Load refused: expected a model repository ID\n", stderr)
            return makeErrorResponse(status: .badRequest, message: Self.repoIdRequired)
        }
        fputs("🔄 [Models] Load: \(SecretRedactor.redact(hfId))\n", stderr)

        do {
            try await orchestrator.switchModel(to: hfId)
        } catch {
            return makeErrorResponse(status: HTTPResponse.Status(code: error.httpStatus),
                                     message: Self.publicMessage(for: error))
        }

        let loadedId = await orchestrator.currentModelId
        let rope     = await orchestrator.ropeStatus
        fputs("✅ [Models] Loaded: \(SecretRedactor.redact(loadedId))\n", stderr)
        var payload: [String: Any] = [
            "id":       Self.claudeLocalId(from: loadedId),
            "display_name": loadedId,
            "object":   "model",
            "created":  Int(Date().timeIntervalSince1970),
            "owned_by": "basalt",
            "status":   "loaded",
        ]
        Self.applyRoPEFields(rope, to: &payload)
        if !rope.loadWarnings.isEmpty {
            payload["warnings"] = rope.loadWarnings
        }
        return makeJSONResponse(payload)
    }

    static let defaultCapabilities: [String] = ["completion", "tools", "thinking", "vision"]

    static func applyRoPEFields(_ status: ModelRoPEStatus, to payload: inout [String: Any]) {
        guard let label = status.ropeLabel else { return }
        payload["rope"] = label
        if let effective = status.effectiveContext {
            payload["effective_context"] = effective
        }
    }
}

enum ModelRESTFilterParser {
    private struct ParseState {
        var raw = ModelFilterRawInput()
        var q: String?
        var name: String?
        var limit: Int?
    }

    private static let recognizedKeys: Set<String> = [
        "q", "name", "author", "quant", "bits", "params", "size",
        "after", "before", "fits_ram", "sort", "order", "direction", "limit",
    ]

    static func hasAnyFilterParameter(queryString: String?) -> Bool {
        guard let queryString, !queryString.isEmpty,
              let items = URLComponents(string: "http://localhost?" + queryString)?.queryItems else {
            return false
        }
        return items.contains { recognizedKeys.contains($0.name.lowercased()) }
    }

    static func parse(
        queryString: String?,
        defaultLimit: Int? = nil,
        maxLimit: Int = 200,
        now: Date = Date()
    ) throws(ModelFilterValidationError) -> ModelFilterQuery {
        guard let queryString, !queryString.isEmpty else {
            var empty = ModelFilterQuery()
            empty.limit = defaultLimit
            return empty
        }
        guard let items = URLComponents(string: "http://localhost?" + queryString)?.queryItems else {
            throw ModelFilterValidationError.invalidRange(field: "query", raw: queryString)
        }
        var state = ParseState()
        var seenSingletons = Set<String>()
        for item in items {
            let key = item.name.lowercased()
            let value = item.value ?? ""
            let canonical = key == "order" ? "direction" : key
            if recognizedKeys.contains(key), key != "author", key != "quant",
               !seenSingletons.insert(canonical).inserted {
                throw ModelFilterValidationError.invalidRange(field: key, raw: value)
            }
            if !applyFacetItem(key: key, value: value, state: &state) {
                try applyControlItem(key: key, value: value, maxLimit: maxLimit, state: &state)
            }
        }
        state.raw.search = state.name ?? state.q
        state.raw.limit = state.limit ?? defaultLimit
        return try state.raw.build(now: now)
    }

    private static func applyFacetItem(key: String, value: String, state: inout ParseState) -> Bool {
        switch key {
        case "q": if !value.isEmpty { state.q = value }
        case "name": if !value.isEmpty { state.name = value }
        case "author": state.raw.authors.append(value)
        case "quant": state.raw.quantizations.append(value)
        case "bits": state.raw.bits = value
        case "params": state.raw.params = value
        case "size": state.raw.size = value
        case "after": state.raw.after = value
        case "before": state.raw.before = value
        default: return false
        }
        return true
    }

    private static func applyControlItem(
        key: String,
        value: String,
        maxLimit: Int,
        state: inout ParseState
    ) throws(ModelFilterValidationError) {
        switch key {
        case "fits_ram":
            if !value.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                state.raw.fitsRAM = try ModelFilterParsers.parseBoolean(value, field: "fits_ram")
            }
        case "sort":
            state.raw.sort = value
        case "order", "direction":
            state.raw.direction = value
        case "limit":
            state.limit = try ModelFilterParsers.parseLimit(value, max: maxLimit)
        default:
            break
        }
    }
}

extension ModelsController {
    struct CachedRow {
        let id: String
        let sizeBytes: Int64
        let sizeFormatted: String
        let isLoaded: Bool
        let facets: ModelDescriptorFacets
    }

    struct ListRenderContext {
        let loadedId: String
        let rope: ModelRoPEStatus
        let now: Int
    }

    func resolveRAMBudgetIfNeeded(_ fitsRAM: Bool) async -> Int64? {
        guard fitsRAM else { return nil }
        if let provider = ramBudgetProvider {
            return await provider()
        }
        let resources = await SystemProfiler().detectResources()
        return MemoryEvaluator.memoryBudget(resources).rawValue
    }

    struct CachedInventory {
        let rows: [CachedRow]
        let byID: [String: CachedRow]
    }

    func loadCachedModelRows(loadedId: String) async -> CachedInventory {
        let cached: [CachedModelInfo]
        if cacheRoot == ModelCache.root {
            cached = await orchestrator.cachedModels()
        } else {
            cached = ModelCache.cachedModels(in: cacheRoot, loadedId: loadedId)
        }
        let allRows = cached.map { info in
            CachedRow(
                id: info.id,
                sizeBytes: info.sizeBytes,
                sizeFormatted: info.sizeFormatted,
                isLoaded: info.isLoaded,
                facets: info.facets
            )
        }
        let embeddingIDs = Set(embeddingModels.map(\.id))
        let byID = Dictionary(allRows.map { ($0.id, $0) }, uniquingKeysWith: { first, _ in first })
        return CachedInventory(rows: allRows.filter { !embeddingIDs.contains($0.id) }, byID: byID)
    }

    private enum ModelListCandidate {
        case cached(CachedRow)
        case embedding(EmbeddingModelInfo, facets: ModelDescriptorFacets)

        var facets: ModelDescriptorFacets {
            switch self {
            case .cached(let row): row.facets
            case .embedding(_, let facets): facets
            }
        }
    }

    func buildListEntries(
        inventory: CachedInventory,
        filter: ModelFilterQuery,
        isFiltered: Bool,
        ramBudget: Int64?,
        context: ListRenderContext
    ) -> [[String: Any]] {
        var rows = inventory.rows
        let usedFallback = rows.isEmpty
        if usedFallback {
            let hfId = context.loadedId.isEmpty ? defaultModelId : context.loadedId
            rows = [CachedRow(id: hfId, sizeBytes: 0, sizeFormatted: "0 B", isLoaded: true, facets: ModelFacetExtractor.extract(id: hfId))]
        } else {
            rows.sort { a, b in a.isLoaded != b.isLoaded ? a.isLoaded : a.id < b.id }
        }
        let embCandidates: [ModelListCandidate] = embeddingModels.map { emb in
            let facets = inventory.byID[emb.id]?.facets ?? ModelFacetExtractor.extract(id: emb.id)
            return .embedding(emb, facets: facets)
        }
        if !isFiltered {
            let cachedEntries = rows.map { renderRow($0, usedFallback: usedFallback, context: context) }
            let embEntries = embCandidates.map { renderCandidate($0, usedFallback: usedFallback, context: context) }
            return cachedEntries + embEntries
        }
        let allCandidates = rows.map(ModelListCandidate.cached) + embCandidates
        let filtered = ModelFilterMatcher.filterAndSort(
            allCandidates,
            by: filter,
            ramBudgetBytes: ramBudget,
            facets: \.facets
        )
        return filtered.map { renderCandidate($0, usedFallback: usedFallback, context: context) }
    }
}

extension ModelsController {
    private func renderCandidate(
        _ candidate: ModelListCandidate,
        usedFallback: Bool,
        context: ListRenderContext
    ) -> [String: Any] {
        switch candidate {
        case .cached(let row):
            return renderRow(row, usedFallback: usedFallback, context: context)
        case .embedding(let emb, let facets):
            var entry: [String: Any] = [
                "id": emb.id,
                "object": "model",
                "created": context.now,
                "owned_by": "basalt",
                "is_loaded": true,
                "task": emb.task.rawValue,
            ]
            Self.applyFacetFields(facets, to: &entry)
            return entry
        }
    }

    private func renderRow(_ row: CachedRow, usedFallback: Bool, context: ListRenderContext) -> [String: Any] {
        var entry: [String: Any] = [
            "id": Self.claudeLocalId(from: row.id),
            "display_name": row.id,
            "object": "model",
            "created": context.now,
            "owned_by": "basalt",
            "is_loaded": row.isLoaded,
            "capabilities": Self.defaultCapabilities,
            "context_window": row.isLoaded ? (context.rope.effectiveContext ?? 32_768) : 32_768,
        ]
        if !usedFallback {
            entry["size_bytes"] = row.sizeBytes
            entry["size_human"] = row.sizeFormatted
        }
        if row.isLoaded { Self.applyRoPEFields(context.rope, to: &entry) }
        Self.applyFacetFields(row.facets, to: &entry)
        return entry
    }

    static func applyFacetFields(_ facets: ModelDescriptorFacets, to payload: inout [String: Any]) {
        if !facets.author.isEmpty { payload["author"] = facets.author }
        if let quant = facets.quantization { payload["quantization"] = quant }
        if !facets.quantizationAliases.isEmpty { payload["quantization_aliases"] = facets.quantizationAliases }
        if let bits = facets.bitWidth { payload["bits"] = bits }
        if let params = facets.parameterBillions { payload["parameter_billions"] = params }
        if let modified = facets.effectiveDate {
            payload["modified_at"] = iso8601String(modified)
        }
    }

    static func iso8601String(_ date: Date) -> String {
        let formatter = ISO8601DateFormatter()
        formatter.formatOptions = [.withInternetDateTime]
        return formatter.string(from: date)
    }
}

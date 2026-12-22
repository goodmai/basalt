import BasaltCore
import Foundation
import Observation

public enum CorpusSelectorError: Error, Sendable, Equatable {
    case unauthorized
    case forbidden
    case hostUnavailable
    case conflictDrift
    case invalidInput(String)
    case transportUnavailable
}

public struct CorpusMixEntryDraft: Sendable, Codable, Equatable, Identifiable {
    public var id: String { sourceID }
    public let sourceID: String
    public var weight: Double
    public var split: String
    public var localPath: String

    public init(sourceID: String, weight: Double, split: String = "train", localPath: String = "") {
        self.sourceID = sourceID
        self.weight = weight
        self.split = split
        self.localPath = localPath
    }
}

public struct CorpusCatalogEnvelope: Sendable, Codable, Equatable {
    public let entries: [CorpusCatalogEntry]
    public let totalCount: Int
    public let availableCount: Int
    public let unavailableCount: Int

    public init(entries: [CorpusCatalogEntry], totalCount: Int, availableCount: Int, unavailableCount: Int) {
        self.entries = entries
        self.totalCount = totalCount
        self.availableCount = availableCount
        self.unavailableCount = unavailableCount
    }
}

public struct CorpusSelectorRESTClient: Sendable {
    public static let maxResponseBytes = 512 * 1024
    private let endpoint: EngineEndpoint
    private let session: URLSession

    public init(endpoint: EngineEndpoint, session: URLSession = .engine) {
        self.endpoint = endpoint
        self.session = session
    }

    public func fetchCatalog(query: CorpusCatalogQuery) async throws(CorpusSelectorError) -> [CorpusCatalogEntry] {
        var request = endpoint.request("api/v1/datasets/catalog")
        var items: [URLQueryItem] = []
        if let lang = query.language { items.append(URLQueryItem(name: "lang", value: lang.rawValue)) }
        if let domain = query.domain { items.append(URLQueryItem(name: "domain", value: domain.rawValue)) }
        if let stage = query.stage { items.append(URLQueryItem(name: "stage", value: stage.rawValue)) }
        if query.commercialOnly { items.append(URLQueryItem(name: "commercial_only", value: "true")) }
        if query.availableOnly { items.append(URLQueryItem(name: "available_only", value: "true")) }
        if let q = query.searchText, !q.isEmpty { items.append(URLQueryItem(name: "q", value: q)) }
        if !items.isEmpty { request.url = request.url?.appending(queryItems: items) }
        let data = try await execute(request)
        do {
            return try JSONDecoder().decode(CorpusCatalogEnvelope.self, from: data).entries
        } catch {
            throw .invalidInput("catalog_decode_failed")
        }
    }

    public func validateMix(_ mix: CorpusMixRequest) async throws(CorpusSelectorError) -> ValidatedCorpusMix {
        let body: Data
        do {
            body = try JSONEncoder().encode(mix)
        } catch {
            throw .invalidInput("mix_encode_failed")
        }
        let data = try await execute(endpoint.request("api/v1/datasets/mix/validate", method: "POST", body: body))
        do {
            return try JSONDecoder().decode(ValidatedCorpusMix.self, from: data)
        } catch {
            throw .invalidInput("mix_decode_failed")
        }
    }

    public func inspectMix(
        _ mix: CorpusMixRequest,
        maxPreviewRows: Int = 8
    ) async throws(CorpusSelectorError) -> CorpusInspectResult {
        struct Payload: Encodable {
            let mix: CorpusMixRequest
            let maxPreviewRows: Int
        }
        let body: Data
        do {
            body = try JSONEncoder().encode(Payload(mix: mix, maxPreviewRows: maxPreviewRows))
        } catch {
            throw .invalidInput("inspect_encode_failed")
        }
        let data = try await execute(endpoint.request("api/v1/datasets/inspect", method: "POST", body: body))
        do {
            return try JSONDecoder().decode(CorpusInspectResult.self, from: data)
        } catch {
            throw .invalidInput("inspect_decode_failed")
        }
    }

    private func execute(_ rawRequest: URLRequest) async throws(CorpusSelectorError) -> Data {
        var request = rawRequest
        request.timeoutInterval = 30
        request.cachePolicy = .reloadIgnoringLocalCacheData
        request.setValue("no-store", forHTTPHeaderField: "Cache-Control")
        request.setValue("application/json", forHTTPHeaderField: "Accept")
        let bytes: URLSession.AsyncBytes
        let response: URLResponse
        do {
            (bytes, response) = try await session.bytes(for: request, delegate: NoRedirects())
        } catch {
            throw .transportUnavailable
        }
        let task = bytes.task
        defer { task.cancel() }
        try Self.checkResponse(response)
        var body = Data()
        do {
            for try await byte in bytes {
                try Task.checkCancellation()
                guard body.count < Self.maxResponseBytes else { throw CorpusSelectorError.invalidInput("response_too_large") }
                body.append(byte)
            }
        } catch let failure as CorpusSelectorError {
            throw failure
        } catch {
            throw .transportUnavailable
        }
        return body
    }

    private static func checkResponse(_ response: URLResponse) throws(CorpusSelectorError) {
        guard let http = response as? HTTPURLResponse else { throw .transportUnavailable }
        switch http.statusCode {
        case 200: return
        case 401: throw .unauthorized
        case 403: throw .forbidden
        case 409: throw .conflictDrift
        case 503: throw .hostUnavailable
        case 400, 413, 415, 422: throw .invalidInput("http_\(http.statusCode)")
        default: throw .transportUnavailable
        }
    }
}

@Observable @MainActor
public final class CorpusSelectorModel {
    public var catalog: [CorpusCatalogEntry]
    public var selectedLanguage: CorpusLanguage?
    public var selectedDomain: CorpusDomain?
    public var selectedStage: CorpusStage?
    public var commercialOnly: Bool = true { didSet { if oldValue != commercialOnly { invalidateValidation() } } }
    public var availableOnly: Bool = false
    public var searchQuery: String = ""
    public var selectedEntries: [CorpusMixEntryDraft] = []
    public var optInAcknowledgements: Set<String> = []
    public var swhidExclusionsText: String = "" { didSet { if oldValue != swhidExclusionsText { invalidateValidation() } } }
    public var rowBudget: Int = 512 { didSet { if oldValue != rowBudget { invalidateValidation() } } }
    public var tokenBudget: Int = 262_144 { didSet { if oldValue != tokenBudget { invalidateValidation() } } }
    public var validatedMix: ValidatedCorpusMix?
    public var inspection: CorpusInspectResult?
    public var errorMessage: String?
    public var isLoading: Bool = false

    @ObservationIgnored private let client: CorpusSelectorRESTClient?
    @ObservationIgnored private var requestGeneration: UInt64 = 0

    public init(
        catalog: [CorpusCatalogEntry] = GlobalCorpusCatalog.entries,
        client: CorpusSelectorRESTClient? = nil
    ) {
        self.catalog = catalog
        self.client = client
    }

    public var filteredCatalog: [CorpusCatalogEntry] {
        var query = CorpusCatalogQuery(
            language: selectedLanguage,
            domain: selectedDomain,
            stage: selectedStage,
            commercialOnly: commercialOnly,
            searchText: searchQuery
        )
        query.availableOnly = availableOnly
        return GlobalCorpusCatalog.filter(query, in: catalog)
    }

    public var estimatedSelectedTokensBillions: Double {
        var total = 0.0
        for draft in selectedEntries {
            if let entry = catalog.first(where: { $0.id == draft.sourceID }) {
                total += entry.tokenEstimateBillions * draft.weight
            }
        }
        return total
    }

    public func toggleSource(_ entry: CorpusCatalogEntry) {
        guard entry.available else {
            errorMessage = "Source '\(entry.id)' is unavailable: \(entry.unavailableReason ?? CorpusAdapterKind.unavailablePortalReason)"
            return
        }
        if let idx = selectedEntries.firstIndex(where: { $0.sourceID == entry.id }) {
            selectedEntries.remove(at: idx)
        } else {
            selectedEntries.append(CorpusMixEntryDraft(sourceID: entry.id, weight: 1.0, split: entry.defaultSplit))
        }
        normalizeWeights()
        invalidateValidation()
    }

    public func setWeight(for sourceID: String, to weight: Double) {
        guard let idx = selectedEntries.firstIndex(where: { $0.sourceID == sourceID }),
              weight.isFinite, (0.0 ... 1.0).contains(weight) else { return }
        selectedEntries[idx].weight = weight
        invalidateValidation()
    }

    public func normalizeWeights() {
        let total = selectedEntries.reduce(0.0) { $0 + $1.weight }
        guard selectedEntries.allSatisfy({ $0.weight.isFinite && (0.0 ... 1.0).contains($0.weight) }),
              total.isFinite, total > 0 else { return }
        for index in selectedEntries.indices {
            selectedEntries[index].weight /= total
        }
        invalidateValidation()
    }

    public func setLocalPath(for sourceID: String, to path: String) {
        guard let idx = selectedEntries.firstIndex(where: { $0.sourceID == sourceID }) else { return }
        selectedEntries[idx].localPath = path
        invalidateValidation()
    }

    public func toggleOptIn(_ token: String) {
        if optInAcknowledgements.contains(token) {
            optInAcknowledgements.remove(token)
        } else {
            optInAcknowledgements.insert(token)
        }
        invalidateValidation()
    }

    public func buildMixRequest() -> CorpusMixRequest {
        let exclusions = Set(
            swhidExclusionsText
                .split(whereSeparator: { $0 == "," || $0.isNewline })
                .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
                .filter { !$0.isEmpty }
        )
        let sources = selectedEntries.map { draft in
            CorpusMixSourceSelection(
                sourceID: draft.sourceID,
                weight: draft.weight,
                split: draft.split,
                localPath: draft.localPath.isEmpty ? nil : draft.localPath
            )
        }
        let compliance = CorpusComplianceConfig(
            commercialOnly: commercialOnly,
            perRecordRightsPolicy: commercialOnly ? .failClosedCommercial : .allowPermissiveResearch,
            optInAcknowledgements: optInAcknowledgements,
            swhidExclusions: exclusions,
            redactPII: true
        )
        let sampling = CorpusSamplingSpec(rowBudget: rowBudget, tokenBudget: tokenBudget)
        return CorpusMixRequest(sources: sources, compliance: compliance, sampling: sampling)
    }

    public func validateLocally() {
        errorMessage = nil
        do throws(BasaltError) {
            validatedMix = try CorpusMixValidator.validate(buildMixRequest(), catalog: catalog)
            inspection = nil
        } catch {
            validatedMix = nil
            inspection = nil
            errorMessage = error.localizedDescription
        }
    }

    private func invalidateValidation() {
        requestGeneration &+= 1
        validatedMix = nil
        inspection = nil
        errorMessage = nil
        isLoading = false
    }
}

extension CorpusSelectorModel {
    public func refreshCatalog() async {
        guard let client else { return }
        let generation = beginRequest()
        var query = CorpusCatalogQuery(
            language: selectedLanguage,
            domain: selectedDomain,
            stage: selectedStage,
            commercialOnly: commercialOnly,
            searchText: searchQuery
        )
        query.availableOnly = availableOnly
        do {
            let entries = try await client.fetchCatalog(query: query)
            guard generation == requestGeneration else { return }
            catalog = entries
            isLoading = false
        } catch {
            handleFailure(error, generation: generation)
        }
    }

    public func validateRemotely() async {
        guard let client else {
            validateLocally()
            return
        }
        let generation = beginRequest()
        let expectedRequest = buildMixRequest()
        do {
            let validated = try await client.validateMix(expectedRequest)
            guard generation == requestGeneration, buildMixRequest() == expectedRequest else { return }
            validatedMix = validated
            inspection = nil
            isLoading = false
        } catch {
            handleFailure(error, generation: generation)
        }
    }

    public func inspectRemotely(maxPreviewRows: Int = 8) async {
        guard let client else { return }
        let generation = beginRequest()
        let expectedRequest = buildMixRequest()
        do {
            let result = try await client.inspectMix(expectedRequest, maxPreviewRows: maxPreviewRows)
            guard generation == requestGeneration, buildMixRequest() == expectedRequest else { return }
            inspection = result
            validatedMix = result.sealedMix
            isLoading = false
        } catch {
            handleFailure(error, generation: generation)
        }
    }

    private func beginRequest() -> UInt64 {
        requestGeneration &+= 1
        isLoading = true
        errorMessage = nil
        return requestGeneration
    }

    private func handleFailure(_ error: CorpusSelectorError, generation: UInt64) {
        guard generation == requestGeneration else { return }
        validatedMix = nil
        inspection = nil
        if error == .unauthorized || error == .forbidden {
            selectedEntries = []
            optInAcknowledgements = []
            swhidExclusionsText = ""
        }
        isLoading = false
        errorMessage = "\(error)"
    }
}

public enum CorpusWebAdminSelectorFragment {
    public static let html = #"""
    <section id="corpus-selector-panel" aria-labelledby="corpus-selector-title">
      <h3 id="corpus-selector-title" data-i18n="datasets.selector.title">10-Language Corpus &amp; Mix Selector</h3>
      <div class="corpus-filters">
        <label><input type="checkbox" id="corpus-commercial-only" checked /> <span data-i18n="datasets.selector.commercialOnly">Commercial-only license gate</span></label>
        <select id="corpus-lang-filter" aria-label="Language"></select>
        <select id="corpus-domain-filter" aria-label="Domain"></select>
        <button type="button" id="corpus-load-btn" data-i18n="datasets.selector.load">Load Catalog</button>
      </div>
      <p id="corpus-status" role="status" aria-live="polite"></p>
      <div id="corpus-catalog-list"></div>
      <div id="corpus-mix-drawer">
        <button type="button" id="corpus-validate-btn" data-i18n="datasets.selector.validate">Validate Mix</button>
        <button type="button" id="corpus-inspect-btn" data-i18n="datasets.selector.inspect">Inspect Sample</button>
        <pre id="corpus-provenance-out"></pre>
      </div>
    </section>
    """#

    public static let css = #"""
    #corpus-selector-panel { padding: 14px; border-radius: 12px; background: var(--bg-surface); border: 1px solid var(--border-subtle); }
    .corpus-filters { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; margin-bottom: 10px; }
    .corpus-badge { padding: 2px 8px; border-radius: 999px; font-size: 12px; font-weight: 600; }
    .corpus-badge-unavailable { background: var(--bg-elevated); color: var(--text-muted); }
    """#

    public static let js = #"""
    async function loadCorpusCatalog(headers) {
      const commercial = document.getElementById('corpus-commercial-only')?.checked ? 'true' : 'false';
      const resp = await fetch('/api/v1/datasets/catalog?commercial_only=' + commercial, { headers, cache: 'no-store' });
      if (!resp.ok) throw new Error('http_' + resp.status);
      return await resp.json();
    }
    async function validateCorpusMix(headers, mixPayload) {
      const resp = await fetch('/api/v1/datasets/mix/validate', {
        method: 'POST', headers: { ...headers, 'Content-Type': 'application/json' },
        body: JSON.stringify(mixPayload), cache: 'no-store'
      });
      if (!resp.ok) throw new Error('http_' + resp.status);
      return await resp.json();
    }
    async function inspectCorpusMix(headers, mixPayload, maxPreviewRows = 8) {
      const resp = await fetch('/api/v1/datasets/inspect', {
        method: 'POST', headers: { ...headers, 'Content-Type': 'application/json' },
        body: JSON.stringify({ mix: mixPayload, maxPreviewRows }), cache: 'no-store'
      });
      if (!resp.ok) throw new Error('http_' + resp.status);
      return await resp.json();
    }
    """#

    public static let englishI18n: [String: String] = [
        "datasets.selector.title": "10-Language Corpus & Mix Selector",
        "datasets.selector.commercialOnly": "Commercial-only license gate",
        "datasets.selector.load": "Load Catalog",
        "datasets.selector.validate": "Validate Mix",
        "datasets.selector.inspect": "Inspect Sample",
        "datasets.selector.unavailable": "Unavailable: interactive portal or raw WARC adapter not bundled",
    ]

    public static let russianI18n: [String: String] = [
        "datasets.selector.title": "Выбор корпусов (10 языков) и микса данных",
        "datasets.selector.commercialOnly": "Только коммерчески допустимые лицензии",
        "datasets.selector.load": "Загрузить каталог",
        "datasets.selector.validate": "Проверить микс",
        "datasets.selector.inspect": "Проверить выборку",
        "datasets.selector.unavailable": "Недоступно: адаптер портала или сырых WARC не встроен",
    ]
}

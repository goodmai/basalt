import BasaltCore
import Darwin
import Foundation

public struct FetchedCorpusPayload: Sendable, Equatable {
    public let records: [CorpusRecord]
    public let rawData: Data
    public let observedRevision: String
    public let contentDigest: CorpusContentDigest

    public init(records: [CorpusRecord], rawData: Data, observedRevision: String, contentDigest: CorpusContentDigest) {
        self.records = records; self.rawData = rawData; self.observedRevision = observedRevision; self.contentDigest = contentDigest
    }
}

public protocol CorpusDeliveryAdapter: Sendable {
    var kind: CorpusAdapterKind { get }

    func fetchRecords(
        source: ResolvedCorpusSource,
        rowLimit: Int,
        limits: CorpusTransferLimits
    ) async throws(BasaltError) -> [CorpusRecord]
}

public struct HFDatasetsServerBoundedAdapter: CorpusDeliveryAdapter {
    public let kind: CorpusAdapterKind = .hfDatasetsServerBounded
    private let transport: any CorpusByteStreamTransport
    private let allowedHosts: Set<String>

    public init(
        transport: any CorpusByteStreamTransport = BoundedCorpusStreamTransport(),
        allowedHosts: Set<String> = ["datasets-server.huggingface.co", "huggingface.co"]
    ) {
        self.transport = transport
        self.allowedHosts = allowedHosts
    }

    public func fetchRecords(source: ResolvedCorpusSource, rowLimit: Int, limits: CorpusTransferLimits) async throws(BasaltError) -> [CorpusRecord] {
        try await fetchPayload(source: source, rowLimit: rowLimit, limits: limits).records
    }

    public func fetchPayload(
        source: ResolvedCorpusSource,
        rowLimit: Int,
        limits: CorpusTransferLimits
    ) async throws(BasaltError) -> FetchedCorpusPayload {
        try await fetchPayload(source: source, rowLimit: rowLimit, limits: limits, catalog: GlobalCorpusCatalog.entries)
    }

    func fetchPayload(
        source: ResolvedCorpusSource,
        rowLimit: Int,
        limits: CorpusTransferLimits,
        catalog: [CorpusCatalogEntry]
    ) async throws(BasaltError) -> FetchedCorpusPayload {
        let requestedRevision = source.pinnedRevision.trimmingCharacters(in: .whitespacesAndNewlines)
        let catalogDefault = catalog.first(where: { $0.id == source.sourceID })?.pinnedRevision
        if !requestedRevision.isEmpty && requestedRevision != catalogDefault {
            throw .invalidRequestStructure(details: "hf_pinned_revision_unsupported:\(source.sourceID)")
        }
        var components = URLComponents(string: "https://datasets-server.huggingface.co/rows")
        components?.queryItems = [
            URLQueryItem(name: "dataset", value: source.repoID),
            URLQueryItem(name: "config", value: "default"),
            URLQueryItem(name: "split", value: source.split),
            URLQueryItem(name: "offset", value: "0"),
            URLQueryItem(name: "length", value: String(min(max(1, rowLimit), 100))),
        ]
        guard let url = components?.url else {
            throw .invalidRequestStructure(details: "hf_invalid_url:\(source.repoID)")
        }
        let response = try await transport.stream(URLRequest(url: url), limits: limits, allowedHosts: allowedHosts)
        guard response.statusCode == 200 else {
            throw .inferenceError("hf_adapter_http_\(response.statusCode)")
        }
        let records = try CorpusRecordJSONParser.parseHFRows(response.data, source: source)
        let rawDigest = CorpusContentDigest(
            sha256: CanonicalManifestDigest.sha256Hex(of: response.data),
            byteLength: response.data.count
        )
        return FetchedCorpusPayload(
            records: records,
            rawData: response.data,
            observedRevision: "unpinned-hf-rows:\(rawDigest.sha256)",
            contentDigest: rawDigest
        )
    }
}

public struct PMCOpenAccessBoundedAdapter: CorpusDeliveryAdapter {
    public let kind: CorpusAdapterKind = .pmcOABounded
    private let transport: any CorpusByteStreamTransport
    private let allowedHosts: Set<String>

    public init(
        transport: any CorpusByteStreamTransport = BoundedCorpusStreamTransport(),
        allowedHosts: Set<String> = ["www.ebi.ac.uk", "pmc-oa-opendata.s3.amazonaws.com", "eutils.ncbi.nlm.nih.gov"]
    ) {
        self.transport = transport
        self.allowedHosts = allowedHosts
    }

    public func fetchRecords(
        source: ResolvedCorpusSource,
        rowLimit: Int,
        limits: CorpusTransferLimits
    ) async throws(BasaltError) -> [CorpusRecord] {
        var components = URLComponents(string: "https://www.ebi.ac.uk/europepmc/webservices/rest/search")
        components?.queryItems = [
            URLQueryItem(name: "query", value: "OPEN_ACCESS:Y"),
            URLQueryItem(name: "format", value: "json"),
            URLQueryItem(name: "pageSize", value: String(min(max(1, rowLimit), 100))),
        ]
        guard let url = components?.url else {
            throw .invalidRequestStructure(details: "pmc_invalid_url")
        }
        let response = try await transport.stream(URLRequest(url: url), limits: limits, allowedHosts: allowedHosts)
        guard response.statusCode == 200 else {
            throw .inferenceError("pmc_adapter_http_\(response.statusCode)")
        }
        return try CorpusRecordJSONParser.parsePMCRecords(response.data, source: source)
    }
}

public struct ArXivMetadataBoundedAdapter: CorpusDeliveryAdapter {
    public let kind: CorpusAdapterKind = .arxivMetadataBounded
    private let transport: any CorpusByteStreamTransport
    private let allowedHosts: Set<String>

    public init(
        transport: any CorpusByteStreamTransport = BoundedCorpusStreamTransport(),
        allowedHosts: Set<String> = ["export.arxiv.org", "oaipmh.arxiv.org"]
    ) {
        self.transport = transport
        self.allowedHosts = allowedHosts
    }

    public func fetchRecords(
        source: ResolvedCorpusSource,
        rowLimit: Int,
        limits: CorpusTransferLimits
    ) async throws(BasaltError) -> [CorpusRecord] {
        var components = URLComponents(string: "https://export.arxiv.org/api/query")
        components?.queryItems = [
            URLQueryItem(name: "search_query", value: "cat:cs.AI"),
            URLQueryItem(name: "max_results", value: String(min(max(1, rowLimit), 100))),
        ]
        guard let url = components?.url else {
            throw .invalidRequestStructure(details: "arxiv_invalid_url")
        }
        let response = try await transport.stream(URLRequest(url: url), limits: limits, allowedHosts: allowedHosts)
        guard response.statusCode == 200 else {
            throw .inferenceError("arxiv_adapter_http_\(response.statusCode)")
        }
        return try CorpusRecordJSONParser.parseArXivRecords(response.data, source: source)
    }
}

public struct SWHIDCodeBoundedAdapter: CorpusDeliveryAdapter {
    public let kind: CorpusAdapterKind = .swhidCodeBounded
    private let transport: any CorpusByteStreamTransport
    private let allowedHosts: Set<String>

    public init(
        transport: any CorpusByteStreamTransport = BoundedCorpusStreamTransport(),
        allowedHosts: Set<String> = ["archive.softwareheritage.org", "softwareheritage.s3.amazonaws.com"]
    ) {
        self.transport = transport
        self.allowedHosts = allowedHosts
    }

    public func fetchRecords(
        source: ResolvedCorpusSource,
        rowLimit: Int,
        limits: CorpusTransferLimits
    ) async throws(BasaltError) -> [CorpusRecord] {
        var components = URLComponents(string: "https://archive.softwareheritage.org/api/1/content/")
        components?.queryItems = [
            URLQueryItem(name: "dataset", value: source.repoID),
            URLQueryItem(name: "limit", value: String(min(max(1, rowLimit), 100))),
        ]
        guard let url = components?.url else {
            throw .invalidRequestStructure(details: "swhid_invalid_url")
        }
        let response = try await transport.stream(URLRequest(url: url), limits: limits, allowedHosts: allowedHosts)
        guard response.statusCode == 200 else {
            throw .inferenceError("swhid_adapter_http_\(response.statusCode)")
        }
        return try CorpusRecordJSONParser.parseSWHIDRecords(response.data, source: source)
    }
}

public struct LocalContainedJSONLAdapter: CorpusDeliveryAdapter {
    public let kind: CorpusAdapterKind = .localContainedJSONL
    public let allowedRoot: URL

    public init(allowedRoot: URL) {
        self.allowedRoot = allowedRoot
    }

    public func fetchRecords(
        source: ResolvedCorpusSource,
        rowLimit: Int,
        limits: CorpusTransferLimits
    ) async throws(BasaltError) -> [CorpusRecord] {
        guard let relativePath = source.localPath?.trimmingCharacters(in: .whitespacesAndNewlines),
              !relativePath.isEmpty else {
            throw .invalidRequestStructure(details: "local_corpus_missing_path")
        }
        let data = try Self.readContainedFile(
            relativePath: relativePath,
            under: allowedRoot,
            maxBytes: limits.maxTransferBytes
        )
        return try CorpusRecordJSONParser.parseJSONLRecords(data, source: source, rowLimit: rowLimit)
    }

    public static func readContainedFile(
        relativePath: String,
        under root: URL,
        maxBytes: Int
    ) throws(BasaltError) -> Data {
        let parts = try validateRelativeParts(relativePath)
        var directory = try openContainedRoot(root)
        for segment in parts.dropLast() {
            let next = try PosixIO.openAt(
                directory: directory,
                name: segment,
                flags: O_RDONLY | O_NONBLOCK | O_DIRECTORY
            )
            directory = next
        }
        let leaf = parts[parts.count - 1]
        let file = try PosixIO.openAt(
            directory: directory,
            name: leaf,
            flags: O_RDONLY | O_NONBLOCK
        )
        let info = try file.stat()
        guard (info.st_mode & S_IFMT) == S_IFREG else {
            throw .invalidRequestStructure(details: "local_corpus_not_regular_file")
        }
        guard info.st_nlink == 1 else {
            throw .invalidRequestStructure(details: "local_corpus_hardlink_rejected")
        }
        guard info.st_size >= 0, info.st_size <= Int64(maxBytes) else {
            throw .contextLengthExceeded(maxTokens: maxBytes, requested: Int(clamping: info.st_size))
        }
        return try file.readAll(maxBytes: maxBytes, path: leaf)
    }

    private static func validateRelativeParts(_ relativePath: String) throws(BasaltError) -> [String] {
        guard !relativePath.hasPrefix("/"), !relativePath.hasPrefix("~"), !relativePath.utf8.contains(0) else {
            throw .invalidRequestStructure(details: "local_corpus_path_escape")
        }
        let parts = relativePath.split(separator: "/", omittingEmptySubsequences: false).map(String.init)
        guard !parts.isEmpty else {
            throw .invalidRequestStructure(details: "local_corpus_missing_path")
        }
        for part in parts {
            guard !part.isEmpty, part != ".", part != ".." else {
                throw .invalidRequestStructure(details: "local_corpus_path_escape")
            }
        }
        return parts
    }

    private static func openContainedRoot(_ root: URL) throws(BasaltError) -> PosixFileDescriptor {
        let components = root.pathComponents
        guard root.isFileURL, components.first == "/", components.count > 1,
              !components.contains(".."), !components.contains("."), !root.path.utf8.contains(0) else {
            throw .invalidRequestStructure(details: "local_corpus_invalid_root")
        }
        let aliases: Set<String> = ["tmp", "var"]
        let base = components.count > 2 && aliases.contains(components[1]) ? "/private" : "/"
        var directory = try PosixIO.openDirectory(path: base)
        for part in components.dropFirst() {
            let next = try PosixIO.openAt(
                directory: directory,
                name: part,
                flags: O_RDONLY | O_NONBLOCK | O_DIRECTORY
            )
            directory = next
        }
        return directory
    }
}

public struct LiveCorpusExecutionHost: CorpusExecutionHost {
    private let hfAdapter: HFDatasetsServerBoundedAdapter
    private let pmcAdapter: PMCOpenAccessBoundedAdapter
    private let arxivAdapter: ArXivMetadataBoundedAdapter
    private let swhidAdapter: SWHIDCodeBoundedAdapter
    private let localAdapter: LocalContainedJSONLAdapter
    private let limits: CorpusTransferLimits
    private let catalog: [CorpusCatalogEntry]
    private let tokenCounter: @Sendable (String) -> Int

    public init(
        transport: any CorpusByteStreamTransport = BoundedCorpusStreamTransport(),
        localRoot: URL,
        limits: CorpusTransferLimits = .default,
        catalog: [CorpusCatalogEntry] = GlobalCorpusCatalog.entries,
        tokenCounter: @escaping @Sendable (String) -> Int = CorpusRowBudgetSampler.defaultTokenCount
    ) {
        self.hfAdapter = HFDatasetsServerBoundedAdapter(transport: transport)
        self.pmcAdapter = PMCOpenAccessBoundedAdapter(transport: transport)
        self.arxivAdapter = ArXivMetadataBoundedAdapter(transport: transport)
        self.swhidAdapter = SWHIDCodeBoundedAdapter(transport: transport)
        self.localAdapter = LocalContainedJSONLAdapter(allowedRoot: localRoot)
        self.limits = limits
        self.catalog = catalog
        self.tokenCounter = tokenCounter
    }

    public func inspectMix(
        _ mix: ValidatedCorpusMix,
        maxPreviewRows: Int = 8
    ) async throws(BasaltError) -> CorpusInspectResult {
        try mix.verifyIntegrity()
        let (bySource, updatedSources) = try await fetchSourcesWithDigests(mix: mix, requireMatchingDigest: false)
        let batch = try CorpusRowBudgetSampler.sample(
            mix: mix,
            recordsBySource: bySource,
            catalog: catalog,
            tokenCounter: tokenCounter
        )
        let sealedMix = try mix.sealed(
            resolvedSources: updatedSources,
            selectedRowsFingerprintSHA256: batch.selectedRowsFingerprintSHA256
        )
        let sealedBatch = SampledCorpusBatch(
            mixID: sealedMix.mixID,
            manifestSHA256: sealedMix.manifestSHA256,
            rows: batch.rows,
            totalTokens: batch.totalTokens,
            rejectedCounts: batch.rejectedCounts,
            selectedRowsFingerprintSHA256: batch.selectedRowsFingerprintSHA256
        )
        return CorpusInspectResult(batch: sealedBatch, sealedMix: sealedMix, maxPreviewRows: maxPreviewRows)
    }

    public func verifyMixBeforeRun(_ mix: ValidatedCorpusMix) async throws(BasaltError) -> SampledCorpusBatch {
        try mix.verifyIntegrity()
        guard let expectedFingerprint = mix.selectedRowsFingerprintSHA256 else {
            throw .invalidRequestStructure(details: "corpusDrift: unsealed mix missing selectedRowsFingerprintSHA256")
        }
        let (bySource, _) = try await fetchSourcesWithDigests(mix: mix, requireMatchingDigest: true)
        let batch = try CorpusRowBudgetSampler.sample(
            mix: mix,
            recordsBySource: bySource,
            catalog: catalog,
            tokenCounter: tokenCounter
        )
        guard batch.selectedRowsFingerprintSHA256 == expectedFingerprint else {
            throw .invalidRequestStructure(details: "corpusDrift: selected rows fingerprint mismatch")
        }
        return batch
    }

    public func materializeForTraining(
        mix: ValidatedCorpusMix,
        expectedManifestSHA256: String
    ) async throws(BasaltError) -> SampledCorpusBatch {
        guard mix.manifestSHA256 == expectedManifestSHA256 else {
            throw .invalidRequestStructure(details: "corpusDrift: mix manifest SHA-256 mismatch")
        }
        guard mix.selectedRowsFingerprintSHA256 != nil else {
            throw .invalidRequestStructure(details: "corpusDrift: unsealed mix missing selectedRowsFingerprintSHA256")
        }
        return try await verifyMixBeforeRun(mix)
    }

    private func fetchSourcesWithDigests(
        mix: ValidatedCorpusMix,
        requireMatchingDigest: Bool
    ) async throws(BasaltError) -> ([String: [CorpusRecord]], [ResolvedCorpusSource]) {
        var bySource: [String: [CorpusRecord]] = [:]
        var updatedSources: [ResolvedCorpusSource] = []
        for source in mix.resolvedSources {
            do { try Task.checkCancellation() } catch { throw .cancelled }
            if source.adapterKind == .localContainedJSONL {
                let (records, updated) = try fetchLocalSource(source, rowLimit: mix.sampling.rowBudget, requireMatchingDigest: requireMatchingDigest)
                bySource[source.sourceID] = records
                updatedSources.append(updated)
            } else if source.adapterKind == .hfDatasetsServerBounded {
                let payload = try await hfAdapter.fetchPayload(
                    source: source,
                    rowLimit: mix.sampling.rowBudget,
                    limits: limits,
                    catalog: catalog
                )
                try validateDigest(
                    actual: payload.contentDigest,
                    expected: source.contentDigest,
                    requireExpected: requireMatchingDigest,
                    label: "remote source '\(source.sourceID)'"
                )
                bySource[source.sourceID] = payload.records
                updatedSources.append(source.withContentDigest(payload.contentDigest))
            } else {
                _ = try resolveAdapter(for: source.adapterKind)
                throw .invalidRequestStructure(details: "adapter_unavailable:\(CorpusAdapterKind.unavailablePortalReason)")
            }
        }
        return (bySource, updatedSources)
    }

    private func fetchLocalSource(
        _ source: ResolvedCorpusSource,
        rowLimit: Int,
        requireMatchingDigest: Bool
    ) throws(BasaltError) -> ([CorpusRecord], ResolvedCorpusSource) {
        guard let relativePath = source.localPath?.trimmingCharacters(in: .whitespacesAndNewlines),
              !relativePath.isEmpty else {
            throw .invalidRequestStructure(details: "local_corpus_missing_path")
        }
        let data = try LocalContainedJSONLAdapter.readContainedFile(
            relativePath: relativePath,
            under: localAdapter.allowedRoot,
            maxBytes: limits.maxTransferBytes
        )
        let actualDigest = CorpusContentDigest(
            sha256: CanonicalManifestDigest.sha256Hex(of: data),
            byteLength: data.count
        )
        try validateDigest(
            actual: actualDigest,
            expected: source.contentDigest,
            requireExpected: requireMatchingDigest,
            label: "local source '\(source.sourceID)'"
        )
        let records = try CorpusRecordJSONParser.parseJSONLRecords(data, source: source, rowLimit: rowLimit)
        return (records, source.withContentDigest(actualDigest))
    }

    private func validateDigest(
        actual: CorpusContentDigest,
        expected: CorpusContentDigest?,
        requireExpected: Bool,
        label: String
    ) throws(BasaltError) {
        if requireExpected {
            guard let expected, expected == actual else {
                throw .invalidRequestStructure(details: "corpusDrift: \(label) content changed")
            }
            return
        }
        if let expected, expected != actual {
            throw .invalidRequestStructure(details: "corpusDrift: \(label) digest mismatch")
        }
    }

    private func resolveAdapter(for kind: CorpusAdapterKind) throws(BasaltError) -> any CorpusDeliveryAdapter {
        switch kind {
        case .hfDatasetsServerBounded: hfAdapter
        case .localContainedJSONL: localAdapter
        case .pmcOABounded, .arxivMetadataBounded, .swhidCodeBounded:
            throw .invalidRequestStructure(details: "adapter_unavailable:\(CorpusAdapterKind.unavailableSchemaReason)")
        case .aiHubPortal, .klueGatedPortal, .commonCrawlRawWARC, .c4RawWARC:
            throw .invalidRequestStructure(details: "adapter_unavailable:\(CorpusAdapterKind.unavailablePortalReason)")
        }
    }
}

private struct HFRowsFeatureEnvelope: Decodable {
    let featureIdx: Int
    let name: String

    enum CodingKeys: String, CodingKey {
        case featureIdx = "feature_idx", name
    }
}

private struct HFRowsPaginatedMetadata: Decodable {
    let features: [HFRowsFeatureEnvelope]
    let numRowsTotal: Int
    let numRowsPerPage: Int
    let partial: Bool

    enum CodingKeys: String, CodingKey {
        case features, numRowsTotal = "num_rows_total", numRowsPerPage = "num_rows_per_page", partial
    }
}

enum CorpusRecordJSONParser {
    static func parseHFRows(_ data: Data, source: ResolvedCorpusSource) throws(BasaltError) -> [CorpusRecord] {
        guard (try? JSONDecoder().decode(HFRowsPaginatedMetadata.self, from: data)) != nil,
              let root = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let rows = root["rows"] as? [[String: Any]] else {
            throw .invalidRequestStructure(details: "hf_invalid_payload")
        }
        let parsed = rows.enumerated().compactMap { index, item in
            let row = (item["row"] as? [String: Any]) ?? item
            return mapObject(row, defaultID: "\(source.sourceID)-\(index)", source: source)
        }
        if !rows.isEmpty && parsed.isEmpty {
            throw .invalidRequestStructure(details: "hf_unrecognized_row_schema")
        }
        return parsed
    }

    static func parsePMCRecords(_ data: Data, source: ResolvedCorpusSource) throws(BasaltError) -> [CorpusRecord] {
        guard let root = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let rows = (root["articles"] as? [[String: Any]]) ?? (root["results"] as? [[String: Any]]) else {
            throw .invalidRequestStructure(details: "pmc_invalid_payload")
        }
        return rows.enumerated().compactMap { index, item in
            mapObject(item, defaultID: (item["pmcid"] as? String) ?? "\(source.sourceID)-\(index)", source: source)
        }
    }

    static func parseArXivRecords(_ data: Data, source: ResolvedCorpusSource) throws(BasaltError) -> [CorpusRecord] {
        guard let root = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let rows = root["records"] as? [[String: Any]] else {
            throw .invalidRequestStructure(details: "arxiv_invalid_payload")
        }
        return rows.enumerated().compactMap { index, item in
            mapObject(item, defaultID: (item["arxiv_id"] as? String) ?? "\(source.sourceID)-\(index)", source: source)
        }
    }

    static func parseSWHIDRecords(_ data: Data, source: ResolvedCorpusSource) throws(BasaltError) -> [CorpusRecord] {
        guard let root = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let rows = root["items"] as? [[String: Any]] else {
            throw .invalidRequestStructure(details: "swhid_invalid_payload")
        }
        return rows.enumerated().compactMap { index, item in
            mapObject(item, defaultID: (item["swhid"] as? String) ?? "\(source.sourceID)-\(index)", source: source)
        }
    }

    static func parseJSONLRecords(
        _ data: Data,
        source: ResolvedCorpusSource,
        rowLimit: Int
    ) throws(BasaltError) -> [CorpusRecord] {
        let text = String(decoding: data, as: UTF8.self)
        var records: [CorpusRecord] = []
        for (index, line) in text.split(whereSeparator: \.isNewline).enumerated() {
            if records.count >= rowLimit { break }
            let trimmed = line.trimmingCharacters(in: .whitespaces)
            if trimmed.isEmpty { continue }
            guard let obj = try? JSONSerialization.jsonObject(with: Data(trimmed.utf8)) as? [String: Any] else {
                throw .invalidRequestStructure(details: "local_jsonl_invalid_line:\(index + 1)")
            }
            if let record = mapObject(obj, defaultID: "\(source.sourceID)-\(index)", source: source),
               record.split == source.split {
                records.append(record)
            }
        }
        return records
    }

    private static func mapObject(
        _ obj: [String: Any],
        defaultID: String,
        source: ResolvedCorpusSource
    ) -> CorpusRecord? {
        let text = (obj["text"] as? String)
            ?? (obj["content"] as? String)
            ?? (obj["abstract"] as? String)
            ?? ""
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return nil }
        let id = (obj["id"] as? String) ?? defaultID
        let spdx = (obj["license_spdx"] as? String) ?? (obj["license"] as? String)
        let commercial = obj["commercial_use"] as? Bool
        let swhid = obj["swhid"] as? String
        let restricted = obj["restricted_reason"] as? String
        let rights = CorpusRecordRights(
            licenseSPDX: spdx,
            commercialUse: commercial,
            swhid: swhid,
            restrictedReason: restricted
        )
        return CorpusRecord(
            id: id,
            sourceID: source.sourceID,
            text: trimmed,
            split: (obj["split"] as? String) ?? source.split,
            language: obj["language"] as? String,
            rights: rights
        )
    }
}

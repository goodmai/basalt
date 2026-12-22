import Foundation

public enum CorpusMixValidator {
    public static let maxSources = 32
    public static let maxRowBudget = 1_000_000
    public static let maxTokenBudget = 1_000_000_000
    public static let weightSumTolerance = 1e-6

    public static func validate(
        _ request: CorpusMixRequest,
        catalog: [CorpusCatalogEntry] = GlobalCorpusCatalog.entries
    ) throws(BasaltError) -> ValidatedCorpusMix {
        try validateSampling(request.sampling)
        let (resolved, warnings) = try resolveAndGateSources(request, catalog: catalog)
        let canonicalSources = resolved.sorted { $0.sourceID.lowercased() < $1.sourceID.lowercased() }
        let policy = CorpusMixPolicySnapshot(
            commercialOnly: request.compliance.commercialOnly,
            perRecordRightsPolicy: request.compliance.perRecordRightsPolicy,
            optInAcknowledgements: canonicalSortedSet(request.compliance.optInAcknowledgements),
            swhidExclusions: canonicalSortedSet(request.compliance.swhidExclusions),
            redactPII: request.compliance.redactPII,
            licenseGatePassed: true
        )
        return try buildValidatedMix(
            resolvedSources: canonicalSources,
            policy: policy,
            sampling: request.sampling,
            warnings: warnings,
            selectedRowsFingerprintSHA256: nil
        )
    }

    static func buildValidatedMix(
        resolvedSources: [ResolvedCorpusSource],
        policy: CorpusMixPolicySnapshot,
        sampling: CorpusSamplingSpec,
        warnings: [String],
        selectedRowsFingerprintSHA256: String?
    ) throws(BasaltError) -> ValidatedCorpusMix {
        let digest = try computeManifestSHA256(
            resolvedSources: resolvedSources,
            policy: policy,
            sampling: sampling,
            selectedRowsFingerprintSHA256: selectedRowsFingerprintSHA256
        )
        let identity = CorpusMixIdentity(
            mixID: "mix-\(digest.prefix(16))",
            manifestSHA256: digest,
            selectedRowsFingerprintSHA256: selectedRowsFingerprintSHA256
        )
        let exclusionsDigest = try CanonicalManifestDigest.sha256Hex(of: policy.swhidExclusions)
        let provenance = EUAIActProvenanceManifest(
            identity: identity,
            policy: policy,
            sources: resolvedSources,
            swhidExclusionsDigest: exclusionsDigest,
            sampling: sampling
        )
        return ValidatedCorpusMix(
            identity: identity,
            policy: policy,
            resolvedSources: resolvedSources,
            sampling: sampling,
            warnings: warnings,
            provenance: provenance
        )
    }
}

extension CorpusMixValidator {
    private struct CanonicalSourceBinding: Codable {
        let sourceID: String
        let effectiveWeight: Double
        let split: String
        let immutableRevisionOrContentSHA256: String
        let contentByteLength: Int?
    }

    private struct CanonicalMixDigestPayload: Codable {
        let sources: [CanonicalSourceBinding]
        let policy: CorpusMixPolicySnapshot
        let sampling: CorpusSamplingSpec
        let selectedRowsFingerprintSHA256: String?
    }

    static func computeManifestSHA256(
        resolvedSources: [ResolvedCorpusSource],
        policy: CorpusMixPolicySnapshot,
        sampling: CorpusSamplingSpec,
        selectedRowsFingerprintSHA256: String?
    ) throws(BasaltError) -> String {
        let bindings = resolvedSources
            .sorted { $0.sourceID.lowercased() < $1.sourceID.lowercased() }
            .map { source in
                CanonicalSourceBinding(
                    sourceID: source.sourceID,
                    effectiveWeight: source.weight,
                    split: source.split,
                    immutableRevisionOrContentSHA256: source.immutableRevisionOrContentSHA256,
                    contentByteLength: source.contentDigest?.byteLength
                )
            }
        let payload = CanonicalMixDigestPayload(
            sources: bindings,
            policy: policy,
            sampling: sampling,
            selectedRowsFingerprintSHA256: selectedRowsFingerprintSHA256
        )
        return try CanonicalManifestDigest.sha256Hex(of: payload)
    }

    private static func validateSampling(_ sampling: CorpusSamplingSpec) throws(BasaltError) {
        guard !sampling.split.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            throw .invalidRequestStructure(details: "invalid_split")
        }
        guard CorpusSamplingSpec.supportedTokenizerIDs.contains(sampling.tokenizerID) else {
            throw .invalidRequestStructure(details: "unsupported_tokenizer_id")
        }
        guard sampling.algorithm == .defaultAlgorithm else {
            throw .invalidRequestStructure(details: "unsupported_sampler_algorithm")
        }
        guard (1 ... maxRowBudget).contains(sampling.rowBudget) else {
            throw .invalidRequestStructure(details: "invalid_row_budget")
        }
        guard (1 ... maxTokenBudget).contains(sampling.tokenBudget) else {
            throw .invalidRequestStructure(details: "invalid_token_budget")
        }
    }

    private static func resolveAndGateSources(
        _ request: CorpusMixRequest,
        catalog: [CorpusCatalogEntry]
    ) throws(BasaltError) -> ([ResolvedCorpusSource], [String]) {
        guard !request.sources.isEmpty, request.sources.count <= maxSources else {
            throw .invalidRequestStructure(details: "invalid_source_count")
        }
        var seenIDs: Set<String> = []
        var weightSum = 0.0
        var resolved: [ResolvedCorpusSource] = []
        var warnings: [String] = []
        for selection in request.sources {
            let trimmedID = selection.sourceID.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !trimmedID.isEmpty else {
                throw .invalidRequestStructure(details: "empty_source_id")
            }
            guard selection.weight.isFinite, selection.weight > 0, selection.weight <= 1.0 else {
                throw .invalidRequestStructure(details: "invalid_weight:\(trimmedID)")
            }
            guard let entry = lookupEntry(trimmedID, in: catalog) else {
                throw .invalidRequestStructure(details: "unknown_source_id:\(trimmedID)")
            }
            let canonicalKey = entry.id.lowercased()
            guard seenIDs.insert(canonicalKey).inserted else {
                throw .invalidRequestStructure(details: "duplicate_source_id:\(entry.id)")
            }
            let decision = CorpusLicenseGate.evaluateSource(entry, config: request.compliance)
            guard decision.allowed else {
                throw .invalidRequestStructure(details: decision.reasonCode ?? "license_gate_rejected:\(entry.id)")
            }
            warnings.append(contentsOf: decision.warnings)
            weightSum += selection.weight
            resolved.append(ResolvedCorpusSource(entry: entry, selection: selection, defaultSplit: request.sampling.split))
        }
        guard weightSum.isFinite, abs(weightSum - 1.0) <= weightSumTolerance else {
            throw .invalidRequestStructure(details: "weights_sum_not_one")
        }
        return (resolved, warnings)
    }

    private static func lookupEntry(_ identifier: String, in catalog: [CorpusCatalogEntry]) -> CorpusCatalogEntry? {
        let lower = identifier.lowercased()
        return catalog.first { $0.id.lowercased() == lower || $0.repoID.lowercased() == lower }
    }

    private static func canonicalSortedSet(_ items: Set<String>) -> [String] {
        Array(Set(items.map { $0.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() }.filter { !$0.isEmpty })).sorted()
    }
}

public enum CorpusRowBudgetSampler {
    private struct OrderedRowDigest: Codable {
        let id: String
        let sourceID: String
        let contentSHA256: String
        let tokenCount: Int
    }

    public static func defaultTokenCount(_ text: String) -> Int {
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return 0 }
        return tokenUnitEndOffsets(in: Array(trimmed.unicodeScalars)).count
    }

    public static func truncateToExactTokens(_ text: String, maxTokens: Int) -> String {
        guard maxTokens > 0 else { return "" }
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return "" }
        let scalars = Array(trimmed.unicodeScalars)
        let ends = tokenUnitEndOffsets(in: scalars)
        guard !ends.isEmpty else { return "" }
        let endIndex = ends[min(maxTokens, ends.count) - 1]
        return String(String.UnicodeScalarView(scalars.prefix(endIndex)))
    }

    private static func tokenUnitEndOffsets(in scalars: [Unicode.Scalar]) -> [Int] {
        var ends: [Int] = []
        var inASCIIRun = false
        for index in scalars.indices {
            let scalar = scalars[index]
            if scalar.properties.isWhitespace {
                if inASCIIRun {
                    ends.append(index)
                    inASCIIRun = false
                }
            } else if scalar.value < 0x80 {
                inASCIIRun = true
            } else {
                if inASCIIRun {
                    ends.append(index)
                    inASCIIRun = false
                }
                ends.append(index + 1)
            }
        }
        if inASCIIRun {
            ends.append(scalars.count)
        }
        return ends
    }

    private static func fitWithinBudget(
        _ text: String,
        maxTokens: Int,
        tokenCounter: @Sendable (String) -> Int
    ) -> (text: String, count: Int)? {
        guard maxTokens > 0 else { return nil }
        let unitTrimmed = truncateToExactTokens(text, maxTokens: maxTokens)
        guard !unitTrimmed.isEmpty else { return nil }
        let unitCount = tokenCounter(unitTrimmed)
        if unitCount > 0, unitCount <= maxTokens {
            return (unitTrimmed, unitCount)
        }
        let scalars = Array(unitTrimmed.unicodeScalars)
        var low = 1
        var high = scalars.count
        var best: (text: String, count: Int)?
        while low <= high {
            let mid = low + (high - low) / 2
            let slice = String(String.UnicodeScalarView(scalars.prefix(mid)))
            let count = tokenCounter(slice)
            if count <= maxTokens {
                if count > 0 { best = (slice, count) }
                low = mid + 1
            } else {
                high = mid - 1
            }
        }
        guard let result = best, result.count > 0, result.count <= maxTokens else { return nil }
        return result
    }

    public static func fingerprint(for rows: [SampledCorpusRow]) throws(BasaltError) -> String {
        let entries = rows.map { row in
            OrderedRowDigest(
                id: row.id,
                sourceID: row.sourceID,
                contentSHA256: CanonicalManifestDigest.sha256Hex(of: Data(row.text.utf8)),
                tokenCount: row.tokenCount
            )
        }
        return try CanonicalManifestDigest.sha256Hex(of: entries)
    }

    public static func sample(
        mix: ValidatedCorpusMix,
        recordsBySource: [String: [CorpusRecord]],
        catalog: [CorpusCatalogEntry] = GlobalCorpusCatalog.entries,
        tokenCounter: @Sendable (String) -> Int = defaultTokenCount
    ) throws(BasaltError) -> SampledCorpusBatch {
        try mix.verifyIntegrity()
        let compliance = CorpusComplianceConfig(
            commercialOnly: mix.commercialOnly,
            perRecordRightsPolicy: mix.perRecordRightsPolicy,
            optInAcknowledgements: Set(mix.optInAcknowledgements),
            swhidExclusions: Set(mix.swhidExclusions),
            redactPII: mix.redactPII
        )
        let sortedSources = mix.resolvedSources.sorted { $0.sourceID.lowercased() < $1.sourceID.lowercased() }
        var rejected: [String: Int] = [:]
        var eligible: [(source: ResolvedCorpusSource, rows: [CorpusRecord])] = []
        for source in sortedSources {
            guard let entry = catalog.first(where: { $0.id == source.sourceID }) else {
                throw .invalidRequestStructure(details: "unknown_source_id:\(source.sourceID)")
            }
            let raw = (recordsBySource[source.sourceID] ?? [])
                .filter { $0.split == source.split }
                .sorted { $0.id < $1.id }
            var kept: [CorpusRecord] = []
            for record in raw {
                let decision = CorpusLicenseGate.evaluateRecord(record, entry: entry, config: compliance)
                if decision.allowed {
                    kept.append(record)
                } else {
                    rejected[decision.reasonCode ?? "rejected", default: 0] += 1
                }
            }
            eligible.append((source, deterministicShuffle(kept, seed: mix.sampling.seed)))
        }
        let sampledRows = collectBoundedRows(eligible: eligible, mix: mix, tokenCounter: tokenCounter)
        let totalTokens = sampledRows.reduce(0) { $0 + $1.tokenCount }
        let selectedFP = try fingerprint(for: sampledRows)
        return SampledCorpusBatch(
            mixID: mix.mixID,
            manifestSHA256: mix.manifestSHA256,
            rows: sampledRows,
            totalTokens: totalTokens,
            rejectedCounts: rejected,
            selectedRowsFingerprintSHA256: selectedFP
        )
    }

    public static func histogram(for rows: [SampledCorpusRow]) -> [Int] {
        var buckets = [Int](repeating: 0, count: 8)
        let bounds = [16, 64, 128, 256, 512, 1024, 2048]
        for row in rows {
            let idx = bounds.firstIndex { row.tokenCount <= $0 } ?? 7
            buckets[idx] += 1
        }
        return buckets
    }

    private static func deterministicShuffle(_ rows: [CorpusRecord], seed: UInt64) -> [CorpusRecord] {
        guard rows.count > 1 else { return rows }
        var copy = rows
        var rng = SplitMix64(seed: seed)
        for index in stride(from: copy.count - 1, through: 1, by: -1) {
            let swapIndex = Int(rng.next() % UInt64(index + 1))
            if swapIndex != index { copy.swapAt(index, swapIndex) }
        }
        return copy
    }

    private static func collectBoundedRows(
        eligible: [(source: ResolvedCorpusSource, rows: [CorpusRecord])],
        mix: ValidatedCorpusMix,
        tokenCounter: @Sendable (String) -> Int
    ) -> [SampledCorpusRow] {
        let quotas = allocateQuotas(sources: eligible.map(\.source), rowBudget: mix.sampling.rowBudget)
        var candidates: [CorpusRecord] = []
        for (idx, bucket) in eligible.enumerated() {
            candidates.append(contentsOf: bucket.rows.prefix(quotas[idx]))
        }
        var output: [SampledCorpusRow] = []
        var usedTokens = 0
        for record in candidates {
            guard output.count < mix.sampling.rowBudget, usedTokens < mix.sampling.tokenBudget else { break }
            let cleanText = mix.redactPII ? CorpusPIIRedactor.redact(record.text) : record.text
            let remaining = mix.sampling.tokenBudget - usedTokens
            let count = tokenCounter(cleanText)
            if count <= 0 { continue }
            if count <= remaining {
                output.append(SampledCorpusRow(id: record.id, sourceID: record.sourceID, text: cleanText, tokenCount: count, split: record.split))
                usedTokens += count
            } else {
                if let fitted = fitWithinBudget(cleanText, maxTokens: remaining, tokenCounter: tokenCounter) {
                    output.append(SampledCorpusRow(id: record.id, sourceID: record.sourceID, text: fitted.text, tokenCount: fitted.count, split: record.split))
                    usedTokens += fitted.count
                }
                break
            }
        }
        return output
    }

    private static func allocateQuotas(sources: [ResolvedCorpusSource], rowBudget: Int) -> [Int] {
        var quotas = sources.map { max(0, Int((Double(rowBudget) * $0.weight).rounded(.down))) }
        var assigned = quotas.reduce(0, +)
        var index = 0
        while assigned < rowBudget, !quotas.isEmpty {
            quotas[index % quotas.count] += 1
            assigned += 1
            index += 1
        }
        return quotas
    }
}

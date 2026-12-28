@testable import BasaltCore
import Foundation
import Testing

private final class FilteredHubURLProtocol: URLProtocol {
    override class func canInit(with request: URLRequest) -> Bool { true }
    override class func canonicalRequest(for request: URLRequest) -> URLRequest { request }

    override func startLoading() {
        let url = request.url ?? URL(fileURLWithPath: "/")
        let body: Data
        if url.path.contains("/api/v1/dolphin/models") {
            let payload = """
            {"Data":{"Models":[
              {"Path":"Qwen","Name":"Qwen3-4B-4bit","Downloads":500,"Stars":20},
              {"Path":"Qwen","Name":"Qwen3-32B-FP8","Downloads":900,"Stars":50}
            ]}}
            """
            body = Data(payload.utf8)
        } else {
            let payload = """
            [
              {"id":"mlx-community/Qwen3-4B-4bit","author":"mlx-community","downloads":800,"likes":40,"tags":["mlx"],"createdAt":"2026-10-10T00:00:00.000Z","lastModified":"2026-10-15T12:00:00.000Z","usedStorage":2400000000,"safetensors":{"total":4000000000}},
              {"id":"Ex0bit/Qwen3.6-35B-A3B-PRISM-MLX-NVFP4","author":"Ex0bit","downloads":2500,"likes":110,"tags":["mlx"],"createdAt":"2026-11-01T00:00:00.000Z","lastModified":"2026-11-20T09:30:00.000Z","usedStorage":19500000000,"safetensors":{"total":35000000000}},
              {"id":"goodmai/Qwen3-32B-MACaQ-4.25bpw","author":"goodmai","downloads":1200,"likes":75,"tags":["mlx","macaq"],"lastModified":"2026-12-01T08:00:00.000Z","usedStorage":17200000000}
            ]
            """
            body = Data(payload.utf8)
        }
        if let response = HTTPURLResponse(
            url: url,
            statusCode: 200,
            httpVersion: nil,
            headerFields: ["Content-Type": "application/json"]
        ) {
            client?.urlProtocol(self, didReceive: response, cacheStoragePolicy: .notAllowed)
        }
        client?.urlProtocol(self, didLoad: body)
        client?.urlProtocolDidFinishLoading(self)
    }

    override func stopLoading() {}
}

@Suite("ModelFilterQuery parsers for numeric ranges, byte sizes, parameter counts and dates (#1775)")
struct ModelFilterQueryTests {
    static let fixedNow = ModelFilterParsers.parseISO8601("2026-12-15T12:00:00Z")!

    @Test(
        "Bit-width range parser accepts exact values, intervals, comparators and comma lists",
        arguments: [
            ("4", 4.0, true, 3.5, false),
            ("2..4", 3.5, true, 4.25, false),
            ("<=4", 4.0, true, 4.25, false),
            ("<4", 3.5, true, 4.0, false),
            (">=3.5", 3.5, true, 3.0, false),
            (">3.5", 4.0, true, 3.5, false),
            ("3,4,8", 4.0, true, 6.0, false),
            ("4.25bpw", 4.25, true, 4.0, false),
            ("4-bit", 4.0, true, 8.0, false),
            ("3..", 8.0, true, 2.0, false),
            ("..4", 2.0, true, 6.0, false),
            ("=4", 4.0, true, 4.5, false),
        ]
    )
    func parsesBitWidthRanges(
        raw: String,
        matchingValue: Double,
        expectedMatch: Bool,
        nonMatchingValue: Double,
        expectedNonMatch: Bool
    ) throws {
        let range = try ModelFilterParsers.parseBitWidthRange(raw)
        #expect(range.contains(matchingValue) == expectedMatch)
        #expect(range.contains(nonMatchingValue) == expectedNonMatch)
    }

    @Test(
        "Byte size range parser supports decimal and binary units",
        arguments: [
            ("9007199254740993B", Int64(9_007_199_254_740_993), true, Int64(9_007_199_254_740_992), false),
            ("9223372036854775807B", Int64.max, true, Int64.max - 1, false),
            ("9223372036.854775807GB", Int64.max, true, Int64.max - 1, false),
            ("1.5B", Int64(2), true, Int64(1), false),
            (".1KiB", Int64(102), true, Int64(103), false),
            ("<=16GB", Int64(16_000_000_000), true, Int64(16_000_000_001), false),
            ("<=16GiB", Int64(17_179_869_184), true, Int64(17_179_869_185), false),
            ("4GB..24GB", Int64(12_000_000_000), true, Int64(25_000_000_000), false),
            (">=512MB", Int64(512_000_000), true, Int64(256_000_000), false),
            ("1.5TB", Int64(1_500_000_000_000), true, Int64(1_000_000_000_000), false),
            ("1024B", Int64(1024), true, Int64(2048), false),
        ]
    )
    func parsesByteSizeRanges(
        raw: String,
        inside: Int64,
        expectedInside: Bool,
        outside: Int64,
        expectedOutside: Bool
    ) throws {
        let range = try ModelFilterParsers.parseByteSizeRange(raw)
        #expect(range.contains(inside) == expectedInside)
        #expect(range.contains(outside) == expectedOutside)
    }

    @Test(
        "Parameter count range parser supports M, B, T and bare billion counts",
        arguments: [
            ("<=14B", 14.0, true, 14.1, false),
            ("7B..35B", 26.0, true, 4.0, false),
            ("0.6B..4B", 0.6, true, 7.0, false),
            ("270M..1B", 0.27, true, 2.0, false),
            ("1T", 1_000.0, true, 500.0, false),
            ("14", 14.0, true, 7.0, false),
        ]
    )
    func parsesParameterRanges(
        raw: String,
        inside: Double,
        expectedInside: Bool,
        outside: Double,
        expectedOutside: Bool
    ) throws {
        let range = try ModelFilterParsers.parseParameterRange(raw)
        #expect(range.contains(inside) == expectedInside)
        #expect(range.contains(outside) == expectedOutside)
    }

    @Test("UTC day bounds include submillisecond instants and exclude midnight of the next day")
    func lastFractionOfDay() throws {
        let day = try #require(try ModelFilterParsers.parseDateRange(after: "2024-02-29", before: "2024-02-29"))
        let midnight = try ModelFilterParsers.parseDate("2024-03-01T00:00:00Z")
        let tail = try ModelFilterParsers.parseDate("2024-03-01T01:59:59.999750+02:00")
        #expect(abs(midnight.timeIntervalSince(tail) - 0.00025) < 1e-6)
        #expect(day.contains(tail))
        #expect(day.contains(midnight.addingTimeInterval(-0.0001)))
        #expect(!day.contains(midnight))
    }

    @Test("Date parser resolves YYYY-MM-DD bounds, ISO-8601 timestamps and relative ages against injected clock")
    func parsesAbsoluteAndRelativeDates() throws {
        let range = try #require(
            try ModelFilterParsers.parseDateRange(after: "2026-10-01", before: "2026-10-01", now: Self.fixedNow)
        )
        let midday = try #require(ModelFilterParsers.parseISO8601("2026-10-01T15:30:00Z"))
        let nextDay = try #require(ModelFilterParsers.parseISO8601("2026-10-02T00:00:01Z"))
        #expect(range.contains(midday))
        #expect(!range.contains(nextDay))

        let sevenDaysAgo = try ModelFilterParsers.parseDate("7d", now: Self.fixedNow, field: "after")
        #expect(abs(Self.fixedNow.timeIntervalSince(sevenDaysAgo) - 7 * 86_400) < 0.001)

        let thirtyDaysAgo = try ModelFilterParsers.parseDate("30d", now: Self.fixedNow, field: "after")
        #expect(abs(Self.fixedNow.timeIntervalSince(thirtyDaysAgo) - 30 * 86_400) < 0.001)

        let twentyFourHoursAgo = try ModelFilterParsers.parseDate("24h", now: Self.fixedNow, field: "after")
        #expect(abs(Self.fixedNow.timeIntervalSince(twentyFourHoursAgo) - 86_400) < 0.001)

        let twoWeeksAgo = try ModelFilterParsers.parseDate("2w", now: Self.fixedNow, field: "after")
        #expect(abs(Self.fixedNow.timeIntervalSince(twoWeeksAgo) - 14 * 86_400) < 0.001)

        let threeMonthsAgo = try ModelFilterParsers.parseDate("3mo", now: Self.fixedNow, field: "after")
        #expect(threeMonthsAgo < thirtyDaysAgo)

        let oneYearAgo = try ModelFilterParsers.parseDate("1y", now: Self.fixedNow, field: "after")
        #expect(oneYearAgo < threeMonthsAgo)
    }

    @Test(
        "Invalid range, size, parameter, date and sort inputs fail with ModelFilterValidationError",
        arguments: [
            "bits:", "bits:abc", "bits:0", "bits:-4", "bits:96", "bits:8..2", "bits:1..2..3", "bits:3,,4", "bits:<=",
            "size:", "size:abc", "size:-5GB", "size:16XB", "size:24GB..4GB",
            "params:", "params:abc", "params:0B", "params:-7B", "params:35B..7B", "params:7Q",
            "size:9223372036854775808B", "size:9223372036.854775808GB", "size:.B", "size:1²B",
            "date:2026-01-+9", "date:2026-02-30T12:00:00Z", "date:2024-02-29T24:61:00Z",
            "date:2026-12-01T10:00:00Zxyz", "date:2026-01-01T00:00:00+02:61",
            "date:", "date:not-a-date", "date:2026-13-01", "date:2026-02-30", "date:0d", "date:-7d", "date:7x",
            "sort:", "sort:bogus", "sort:size:sideways",
            "bool:maybe", "limit:0", "limit:-3", "limit:abc",
        ]
    )
    func rejectsInvalidInputs(_ spec: String) {
        let parts = spec.split(separator: ":", maxSplits: 1, omittingEmptySubsequences: false)
        let kind = String(parts[0])
        let raw = parts.count > 1 ? String(parts[1]) : ""
        #expect(throws: ModelFilterValidationError.self) {
            switch kind {
            case "bits": _ = try ModelFilterParsers.parseBitWidthRange(raw)
            case "size": _ = try ModelFilterParsers.parseByteSizeRange(raw)
            case "params": _ = try ModelFilterParsers.parseParameterRange(raw)
            case "date": _ = try ModelFilterParsers.parseDate(raw, now: Self.fixedNow, field: "after")
            case "sort": _ = try ModelSortOrder.parse(raw)
            case "bool": _ = try ModelFilterParsers.parseBoolean(raw, field: "fits_ram")
            case "limit": _ = try ModelFilterParsers.parseLimit(raw)
            default: Issue.record("Unknown test kind \(kind)")
            }
        }
    }

    @Test("Inverted date range throws invertedDateRange and ModelFilterQuery round-trips Codable")
    func invertedDatesAndCodableRoundTrip() throws {
        #expect(throws: ModelFilterValidationError.self) {
            _ = try ModelFilterParsers.parseDateRange(after: "2026-12-10", before: "2026-12-01", now: Self.fixedNow)
        }
        var raw = ModelFilterRawInput()
        raw.search = "qwen*4bit"
        raw.authors = ["mlx-community,Ex0bit"]
        raw.quantizations = ["4bit,nvfp4"]
        raw.bits = "2..4"
        raw.params = "4B..35B"
        raw.size = "<=24GB"
        raw.after = "30d"
        raw.fitsRAM = true
        raw.sort = "size:desc"
        raw.limit = 15

        let query = try raw.build(now: Self.fixedNow)
        #expect(query.authors == ["mlx-community", "Ex0bit"])
        #expect(query.quantizations == ["4bit", "nvfp4"])
        #expect(query.sort == .size && query.sortDirection == .descending)
        #expect(query.singleAuthorForPushdown == nil)
        #expect(query.searchForPushdown == "qwen")
        #expect(query.needsClientSideFiltering)

        let encoded = try JSONEncoder().encode(query)
        let decoded = try JSONDecoder().decode(ModelFilterQuery.self, from: encoded)
        #expect(decoded == query)

        var allAuthors = ModelFilterRawInput()
        allAuthors.authors = ["*"]
        #expect(try allAuthors.build(now: Self.fixedNow).authors.isEmpty)
    }
}

@Suite("ModelFacetExtractor extraction, config.json overrides, matching and nil-last sorting (#1775)")
struct ModelFacetExtractorTests {
    @Test(
        "Extracts author, quantization, bit width and parameter counts across MoE, Gemma E-series, fractional BPW, IQ and FP8 names",
        arguments: [
            ("Ex0bit/Qwen3.6-35B-A3B-PRISM-MLX-NVFP4", "Ex0bit", "nvfp4", 4.0 as Double?, 35.0 as Double?, 3.0 as Double?),
            ("Ex0bit/MYTHOS-26B-A4B-PRISM-PRO-DQ-MLX", "Ex0bit", "dq", nil, 26.0, 4.0),
            ("mlx-community/gemma-4-e2b-it-4bit", "mlx-community", "4bit", 4.0, 2.0, nil),
            ("mlx-community/Qwen3-0.6B-4bit", "mlx-community", "4bit", 4.0, 0.6, nil),
            ("goodmai/Qwen3-32B-MACaQ-4.25bpw", "goodmai", "macaq", 4.25, 32.0, nil),
            ("bartowski/Llama-3.3-70B-Instruct-IQ3_XXS-GGUF", "bartowski", "iq3_xxs", 3.0, 70.0, nil),
            ("Qwen/Qwen3-32B-FP8", "Qwen", "fp8", 8.0, 32.0, nil),
            ("mlx-community/gemma-3-270m-it-4bit", "mlx-community", "4bit", 4.0, 0.27, nil),
            ("mlx-community/Mixtral-8x7B-Instruct-v0.1-4bit", "mlx-community", "4bit", 4.0, 56.0, nil),
        ]
    )
    func extractsExpectedFacets(
        repoId: String,
        expectedAuthor: String,
        expectedQuant: String,
        expectedBits: Double?,
        expectedParams: Double?,
        expectedActive: Double?
    ) {
        let facets = ModelFacetExtractor.extract(id: repoId)
        #expect(facets.author == expectedAuthor)
        #expect(facets.quantization == expectedQuant)
        #expect(facets.bitWidth == expectedBits)
        #expect(facets.parameterBillions == expectedParams)
        #expect(facets.activeParameterBillions == expectedActive)
    }

    @Test("Local config.json quantization fields override repo name heuristics and exclude stale bit aliases")
    func configOverridesNameHeuristics() throws {
        let bitsOverride = ModelFacetExtractor.extract(
            id: "mlx-community/Qwen3-4B-4bit",
            config: ["quantization": ["bits": 3, "group_size": 64]]
        )
        #expect(bitsOverride.quantization == "3bit")
        #expect(bitsOverride.bitWidth == 3.0)
        #expect(ModelFilterMatcher.matches(bitsOverride, query: ModelFilterQuery(quantizations: ["3bit"])))
        #expect(!ModelFilterMatcher.matches(bitsOverride, query: ModelFilterQuery(quantizations: ["4bit"])))

        let fp8Override = ModelFacetExtractor.extract(
            id: "org/CustomModel-14B",
            config: ["quantization_config": ["quant_method": "fp8"]]
        )
        #expect(fp8Override.quantization == "fp8")
        #expect(fp8Override.bitWidth == 8.0)

        let macaqOverride = ModelFacetExtractor.extract(
            id: "goodmai/Flint-40B-A2.5B",
            config: ["macaq": ["avg_bits": 4.25]]
        )
        #expect(macaqOverride.quantization == "macaq")
        #expect(macaqOverride.bitWidth == 4.25)

        let vlmOverride = ModelFacetExtractor.extract(
            id: "org/VLM-8B",
            config: ["text_config": ["quantization": ["bits": 6, "group_size": 64]]]
        )
        #expect(vlmOverride.bitWidth == 6.0)

        let dtypeFallback = ModelFacetExtractor.extract(
            id: "org/Dense-7B",
            config: ["torch_dtype": "bfloat16"]
        )
        #expect(dtypeFallback.quantization == "bf16")
        #expect(dtypeFallback.bitWidth == 16.0)
    }

    @Test("Sorting always places nil keys last in both ascending and descending order")
    func sortingPlacesNilLastInBothDirections() {
        let a = ModelFacetExtractor.extract(
            id: "org/alpha-4bit",
            metadata: ModelFacetMetadata(sizeBytes: 2_000_000_000)
        )
        let b = ModelFacetExtractor.extract(
            id: "org/beta-8bit",
            metadata: ModelFacetMetadata(sizeBytes: 8_000_000_000)
        )
        let unknown = ModelFacetExtractor.extract(id: "org/gamma-unknown")
        let items = [unknown, b, a]

        var ascSize = ModelFilterQuery()
        ascSize.sort = .size
        ascSize.sortDirection = .ascending
        #expect(ModelFilterMatcher.filterAndSort(items, by: ascSize, facets: { $0 }).map(\.id) == [a.id, b.id, unknown.id])

        var descSize = ModelFilterQuery()
        descSize.sort = .size
        descSize.sortDirection = .descending
        #expect(ModelFilterMatcher.filterAndSort(items, by: descSize, facets: { $0 }).map(\.id) == [b.id, a.id, unknown.id])

        var ascBits = ModelFilterQuery()
        ascBits.sort = .bits
        ascBits.sortDirection = .ascending
        #expect(ModelFilterMatcher.filterAndSort(items, by: ascBits, facets: { $0 }).map(\.id) == [a.id, b.id, unknown.id])

        var descBits = ModelFilterQuery()
        descBits.sort = .bits
        descBits.sortDirection = .descending
        #expect(ModelFilterMatcher.filterAndSort(items, by: descBits, facets: { $0 }).map(\.id) == [b.id, a.id, unknown.id])
    }

    @Test("HuggingFaceHub query pushdown, over-fetch, ModelCache local filter and ModelScopeHubClient filter work end-to-end")
    func hubLocalAndModelScopeFiltering() async throws {
        var raw = ModelFilterRawInput()
        raw.search = "Qwen"
        raw.bits = "<=4.25"
        raw.size = "<=20GB"
        raw.sort = "date"
        raw.limit = 5
        let filter = try raw.build(now: ModelFilterQueryTests.fixedNow)

        let queryItems = HuggingFaceHub.hubQueryItems(
            for: filter,
            defaultAuthor: "mlx-community",
            libraryParam: ("library", "mlx"),
            defaultLimit: 20
        )
        let expanded = queryItems.filter { $0.name == "expand[]" }.compactMap(\.value)
        #expect(!expanded.contains("usedStorage"))
        #expect(expanded.contains("safetensors"))
        #expect(expanded.contains("lastModified"))
        #expect(queryItems.first { $0.name == "limit" }?.value == "50")
        #expect(queryItems.first { $0.name == "sort" }?.value == "lastModified")

        let cfg = URLSessionConfiguration.ephemeral
        cfg.protocolClasses = [FilteredHubURLProtocol.self]
        let hub = HuggingFaceHub(configuration: cfg)
        let hubMatches = try await hub.searchCatalog(filter: filter, ramBudgetBytes: 24_000_000_000)
        #expect(hubMatches.map(\.id) == [
            "goodmai/Qwen3-32B-MACaQ-4.25bpw",
            "Ex0bit/Qwen3.6-35B-A3B-PRISM-MLX-NVFP4",
            "mlx-community/Qwen3-4B-4bit",
        ])

        let msClient = ModelScopeHubClient(configuration: cfg)
        var msFilter = ModelFilterQuery()
        msFilter.quantizations = ["fp8"]
        let msMatches = try await msClient.searchModels(filter: msFilter)
        #expect(msMatches.map(\.id) == ["Qwen/Qwen3-32B-FP8"])

        let root = FileManager.default.temporaryDirectory.appendingPathComponent("basalt-filter-cache-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        let m1 = root.appendingPathComponent("models--mlx-community--Qwen3-4B-4bit/snapshots/main")
        let m2 = root.appendingPathComponent("models--goodmai--Custom-14B/snapshots/main")
        try FileManager.default.createDirectory(at: m1, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: m2, withIntermediateDirectories: true)
        try Data(#"{"quantization":{"bits":4,"group_size":64}}"#.utf8).write(to: m1.appendingPathComponent("config.json"))
        try Data(#"{"quantization":{"bits":3,"group_size":64}}"#.utf8).write(to: m2.appendingPathComponent("config.json"))

        var localFilter = ModelFilterQuery()
        localFilter.bitWidth = try ModelFilterParsers.parseBitWidthRange("3")
        let localMatches = ModelCache.localModels(in: root, filter: localFilter)
        #expect(localMatches.map(\.id) == ["goodmai/Custom-14B"])
        #expect(localMatches.first?.bitWidth == 3.0)
        #expect(localMatches.first?.author == "goodmai")
    }
}

extension ModelFacetExtractorTests {
    @Test("ModelFacetExtractor and ModelFilterParsers bound extreme numbers without trapping (C1)")
    func modelFacetExtremeNumbers() throws {
        let extreme = ModelFacetExtractor.extract(id: "org/2x99999999999999999999B-4bit")
        #expect(extreme.parameterBillions == nil)
        #expect(extreme.formattedParameterSize == nil)

        let normalMoE = ModelFacetExtractor.extract(id: "org/8x7B-4bit")
        #expect(normalMoE.parameterBillions == 56.0)
        #expect(normalMoE.formattedParameterSize == "56B")

        let maxSize = ModelFacetExtractor.extract(
            id: "org/Qwen3-32B-4bit",
            metadata: ModelFacetMetadata(sizeBytes: Int64.max)
        )
        #expect(maxSize.estimatedRequiredRAMBytes == nil)

        let safeSize = ModelFacetExtractor.extract(
            id: "org/Qwen3-32B-4bit",
            metadata: ModelFacetMetadata(sizeBytes: 1_000_000_000)
        )
        #expect(safeSize.estimatedRequiredRAMBytes == 1_150_000_000)

        let hfExtreme = HFModelInfo(id: "org/2x99999999999999999999B", downloads: 1, likes: 1, tags: nil)
        #expect(hfExtreme.parameterSize == "?")

        #expect(throws: ModelFilterValidationError.self) {
            _ = try ModelFilterParsers.parseParameterRange("1e308T")
        }
        #expect(throws: ModelFilterValidationError.self) {
            _ = try ModelFilterParsers.parseByteSizeRange("999999999TB")
        }
    }

    @Test("Quantization canonical aliases cover PHOTON, SINQ, QTIP, BlockFP8, affine, mlx and reject unrelated names (M3)")
    func quantAliasRoundTrip() throws {
        let photon = ModelFacetExtractor.extract(id: "goodmai/Test-PHOTON-4bit")
        #expect(photon.quantizationAliases.contains("photon") && photon.quantizationAliases.contains("4bit"))

        let sinq = ModelFacetExtractor.extract(id: "goodmai/Qwen3-SINQ-4bit")
        #expect(sinq.quantizationAliases.contains("sinq"))

        let qtip = ModelFacetExtractor.extract(id: "goodmai/Qwen3-QTIP-2bit")
        #expect(qtip.quantizationAliases.contains("qtip"))

        let blockfp8 = ModelFacetExtractor.extract(id: "goodmai/Qwen3-BlockFP8")
        #expect(blockfp8.quantizationAliases.contains("blockfp8") && blockfp8.quantizationAliases.contains("fp8"))

        let affineMLX = ModelFacetExtractor.extract(id: "goodmai/Qwen3-4B-affine-MLX")
        #expect(affineMLX.quantizationAliases.contains("affine") && affineMLX.quantizationAliases.contains("mlx"))

        let cfgAffine = ModelFacetExtractor.extract(
            id: "goodmai/Custom-Model",
            config: ["quantization": ["mode": "affine", "bits": 4]]
        )
        #expect(cfgAffine.quantizationAliases.contains("affine") && cfgAffine.quantizationAliases.contains("4bit"))

        let local = LocalCachedModel(
            id: "goodmai/Custom-Model", sizeBytes: 1024, sizeHuman: "1 KB",
            modifiedAt: nil, path: "/tmp/m", facets: cfgAffine
        )
        #expect(local.facets.quantizationAliases.contains("affine"))

        let plain = ModelFacetExtractor.extract(id: "goodmai/Plain-Chat-Model")
        #expect(plain.quantizationAliases.isEmpty)
    }

    @Test("HF safetensors.totalFileSize decodes size safely and handles nil unknowns (H1)")
    func hubSupportedExpansionsAndSafetensorsSize() throws {
        let json = Data(#"""
        [
          {"id":"mlx-community/Qwen3-4B-4bit","downloads":10,"likes":2,"safetensors":{"total":4000000000,"totalFileSize":2508288736}},
          {"id":"mlx-community/Unknown-Size-4bit","downloads":5,"likes":1}
        ]
        """#.utf8)
        let decoded = try JSONDecoder().decode([HFModelInfo].self, from: json)
        try #require(decoded.count == 2)
        #expect(decoded[0].facets.sizeBytes == 2_508_288_736)
        #expect(decoded[1].facets.sizeBytes == nil)
    }
}

extension ModelFacetExtractorTests {
    @Test("Imported GGUF modules override the base dtype and match canonical quant filters", arguments: [
        ("q4K", "q4_k", 4.0), ("q6K", "q6_k", 6.0), ("q4_0", "q4_0", 4.0),
        ("q8_0", "q8_0", 8.0), ("iq4XS", "iq4_xs", 4.0), ("iq3XXS", "iq3_xxs", 3.0),
        ("mxfp4", "mxfp4", 4.0)
    ])
    func nativeGGUFQuantization(type: String, quant: String, bits: Double) {
        let config: [String: Any] = [
            "dtype": "bfloat16",
            "gguf_quantization": ["a": ["type": type], "b": ["type": type]]
        ]
        let facets = ModelFacetExtractor.extract(id: "org/neutral", config: config)
        #expect(facets.quantization == quant)
        #expect(facets.bitWidth == bits)
        for alias in [type, quant, "gguf"] {
            #expect(ModelFilterMatcher.matches(facets, query: ModelFilterQuery(quantizations: [alias])))
        }
        #expect(!ModelFilterMatcher.matches(facets, query: ModelFilterQuery(quantizations: ["bf16"])))
    }

    @Test("Native MACaQ and QTIP manifests retain fractional budgets and nested module widths")
    func nativeQuantizationBudgets() {
        let layers = ["a": ["bits": 3], "b": ["bits": 4]]
        let macaq: [String: Any] = ["moe_bpw": 3.25, "modules": layers, "bits": 4]
        let mix = ModelFacetExtractor.extract(id: "org/test-bf16", config: ["macaq_quantization": macaq])
        #expect(mix.quantization == "macaq")
        #expect(mix.bitWidth == 3.25)
        #expect(!mix.quantizationAliases.contains("bf16"))
        #expect(ModelFilterMatcher.matches(mix, query: ModelFilterQuery(quantizations: ["3.25bpw"])))
        let spec = ["macaq_quantization": ["modules": ["a": ["bits": 3]]]]
        let single = ModelFacetExtractor.extract(id: "org/test", config: ["text_config": spec])
        #expect(single.bitWidth == 3)
        let qtip = ModelFacetExtractor.extract(id: "org/test", config: [
            "torch_dtype": "float16", "qtip_quantization": ["bpw": 2.5]
        ])
        #expect(qtip.quantization == "qtip")
        #expect(qtip.bitWidth == 2.5)
    }

    @Test(arguments: ["org/Qwen3-8B-4bit", "org/source-Q4_K_M", "org/source-MXFP8"])
    func packedManifestsOverrideSourceNames(id: String) throws {
        let gguf = ["a": ["type": "q4K"], "b": ["type": "q6K"]]
        let layers = ["a": ["bits": 3], "b": ["bits": 4]]
        let macaq: [String: Any] = ["modules": layers, "moe_bpw": 3.25]
        let packed = ModelFacetExtractor.extract(id: id, config: ["gguf_quantization": gguf])
        let mixed = ModelFacetExtractor.extract(id: id, config: ["macaq_quantization": ["modules": layers]])
        let budget = ModelFacetExtractor.extract(id: id, config: ["text_config": ["macaq_quantization": macaq]])
        let stale = ModelFilterQuery(quantizations: ["4bit", "8bit", "mxfp8", "q4_k_m"])
        var bits = ModelFilterQuery()
        bits.bitWidth = try ModelFilterParsers.parseBitWidthRange("4")
        for model in [packed, mixed, budget] {
            #expect(!ModelFilterMatcher.matches(model, query: stale))
            #expect(!ModelFilterMatcher.matches(model, query: bits))
        }
        #expect(packed.quantizationAliases == ["gguf"])
        #expect(packed.bitWidth == nil)
        #expect(mixed.quantizationAliases == ["macaq"])
        #expect(mixed.bitWidth == nil)
        #expect(budget.bitWidth == 3.25)
        #expect(!budget.quantizationAliases.contains("gguf"))
        #expect(ModelFilterMatcher.matches(budget, query: ModelFilterQuery(quantizations: ["3.25bpw"])))
    }

    @Test("Local model round trips preserve mixed widths and retain legacy name inference")
    func localPackedRoundTrip() throws {
        let id = "org/model-4bit"
        let config = ["macaq_quantization": ["modules": ["a": ["bits": 3], "b": ["bits": 4]]]]
        let mixed = ModelFacetExtractor.extract(id: id, config: config)
        let model = LocalCachedModel(
            id: id, sizeBytes: 1024, sizeHuman: "1 KB", modifiedAt: nil, path: "/tmp/m", facets: mixed
        )
        let data = try JSONEncoder().encode(model)
        let decoded = try JSONDecoder().decode(LocalCachedModel.self, from: data)
        #expect(decoded.facets.bitWidth == nil)
        #expect(decoded.facets.quantization == "macaq")
        #expect(decoded.facets.quantizationAliases == ["macaq"])
        #expect(!ModelFilterMatcher.matches(decoded.facets, query: ModelFilterQuery(quantizations: ["4bit"])))

        let json = #"{"id":"org/model-4bit","size_bytes":1024,"size_human":"1 KB","path":"/tmp/m"}"#
        let legacy = try JSONDecoder().decode(LocalCachedModel.self, from: Data(json.utf8))
        #expect(legacy.facets.bitWidth == 4)
        #expect(legacy.facets.quantizationAliases.contains("4bit"))
    }

    @Test("Mixed modules do not imply a uniform width and malformed manifests fall through")
    func mixedQuantization() {
        let gguf = ["a": ["type": "q4K"], "b": ["type": "q6K"]]
        let mixed = ModelFacetExtractor.extract(id: "org/test", config: ["gguf_quantization": gguf])
        #expect(mixed.quantization == "gguf")
        #expect(mixed.bitWidth == nil)
        #expect(!mixed.quantizationAliases.contains("4bit"))
        let formats: [String: Any] = [
            "dtype": "bfloat16", "qtip_quantization": ["bpw": true],
            "gguf_quantization": ["layer": ["type": "unknown"]], "macaq_quantization": ["modules": [:]]
        ]
        let fallback = ModelFacetExtractor.extract(id: "org/test", config: formats)
        #expect(fallback.quantization == "bf16")
        #expect(fallback.bitWidth == 16)
    }
}

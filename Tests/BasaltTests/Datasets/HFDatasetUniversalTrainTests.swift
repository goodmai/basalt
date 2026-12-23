import ArgumentParser
import Foundation
import Synchronization
import Testing
@testable import BasaltCLI
@testable import BasaltCore
@testable import BasaltInference

private final class SequenceCorpusTransport: CorpusHTTPTransport {
    private let handler: @Sendable (URLRequest, Int) throws -> CorpusHTTPResponse
    let requests = Mutex<[URLRequest]>([])

    init(_ handler: @escaping @Sendable (URLRequest, Int) throws -> CorpusHTTPResponse) {
        self.handler = handler
    }

    func fetch(_ request: URLRequest) async throws -> (Int, Data) {
        let response = try await fetchResponse(request)
        return (response.statusCode, response.data)
    }

    func fetchResponse(_ request: URLRequest) async throws -> CorpusHTTPResponse {
        let index = requests.withLock { list in
            let current = list.count
            list.append(request)
            return current
        }
        return try handler(request, index)
    }
}

private final class StreamingLinesCorpusTransport: CorpusHTTPTransport {
    private let responseHandler: @Sendable (URLRequest) throws -> CorpusHTTPResponse
    private let lineProvider: @Sendable (URLRequest) -> [String]?
    let linesYielded = Mutex<Int>(0)
    let requests = Mutex<[URLRequest]>([])

    init(
        responseHandler: @escaping @Sendable (URLRequest) throws -> CorpusHTTPResponse,
        lineProvider: @escaping @Sendable (URLRequest) -> [String]?
    ) {
        self.responseHandler = responseHandler
        self.lineProvider = lineProvider
    }

    func fetch(_ request: URLRequest) async throws -> (Int, Data) {
        let r = try await fetchResponse(request)
        return (r.statusCode, r.data)
    }

    func fetchResponse(_ request: URLRequest) async throws -> CorpusHTTPResponse {
        requests.withLock { $0.append(request) }
        return try responseHandler(request)
    }

    func streamLines(
        _ request: URLRequest,
        maxBytes: Int,
        maxLineBytes: Int,
        onLine: (String) throws -> Bool
    ) async throws -> CorpusHTTPResponse {
        requests.withLock { $0.append(request) }
        guard let lines = lineProvider(request) else {
            return try responseHandler(request)
        }
        var total = 0
        for line in lines {
            let lineLen = line.utf8.count
            if total + lineLen + 1 > maxBytes || lineLen > maxLineBytes {
                throw CorpusTransferLimitError.responseTooLarge(limit: lineLen > maxLineBytes ? maxLineBytes : maxBytes)
            }
            total += lineLen + 1
            linesYielded.withLock { $0 += 1 }
            if !(try onLine(line)) { break }
        }
        return CorpusHTTPResponse(statusCode: 200, data: Data(), headers: [:])
    }
}

private final class SleepRecorder: Sendable {
    let delays = Mutex<[Duration]>([])

    func record(_ duration: Duration) async throws {
        delays.withLock { $0.append(duration) }
    }

    var values: [Duration] { delays.withLock { $0 } }
}

private func makeScratchHome(_ label: String) -> URL {
    FileManager.default.temporaryDirectory.appending(path: "basalt-hf-univ-\(label)-\(UUID().uuidString)")
}

private func sampleRowsJSON(_ pairs: [(String, String)]) -> Data {
    let rows = pairs.map { ["row": ["prompt": $0.0, "response": $0.1]] }
    let payload: [String: Any] = ["rows": rows]
    return (try? JSONSerialization.data(withJSONObject: payload)) ?? Data()
}

private func revisionJSON(_ sha: String) -> Data {
    Data("{\"sha\":\"\(sha)\"}".utf8)
}

@Suite("HFDatasetStreamer retries, Retry-After, Hub fallback, revision, and offset (#1711)")
struct HFDatasetStreamerResilienceTests {
    @Test("Retries HTTP 429 honoring case-insensitive Retry-After header and completes without real sleep")
    func retry429HonorsRetryAfter() async throws {
        let home = makeScratchHome("429")
        defer { try? FileManager.default.removeItem(at: home) }
        let sleeps = SleepRecorder()
        let transport = SequenceCorpusTransport { _, idx in
            if idx == 0 {
                return CorpusHTTPResponse(statusCode: 429, data: Data("rate limited".utf8), headers: ["retry-after": "3"])
            }
            if idx == 1 {
                return CorpusHTTPResponse(statusCode: 429, data: Data("rate limited".utf8), headers: ["Retry-After": "1.5"])
            }
            return CorpusHTTPResponse(statusCode: 200, data: sampleRowsJSON([("Q1", "A1"), ("Q2", "A2")]))
        }
        let spec = CorpusSourceSpec(source: "hf:acme/retries", subset: "default", split: "train", maxRows: 2)
        let fetched = try await HFDatasetStreamer.load(
            spec,
            transport: transport,
            home: home,
            environment: [:],
            sleeper: { try await sleeps.record($0) }
        )
        #expect(fetched.rowCount == 2)
        #expect(sleeps.values == [.seconds(3), .seconds(1.5)])
        #expect(transport.requests.withLock { $0.count } == 3)
    }

    @Test("Exhausts exponential backoff retries on HTTP 500 and surfaces inference error")
    func retry5xxExhaustion() async throws {
        let home = makeScratchHome("5xx")
        defer { try? FileManager.default.removeItem(at: home) }
        let sleeps = SleepRecorder()
        let transport = SequenceCorpusTransport { _, _ in
            CorpusHTTPResponse(statusCode: 500, data: Data("boom".utf8))
        }
        let spec = CorpusSourceSpec(source: "hf:acme/failing", subset: "default", split: "train", maxRows: 2)
        let error = await #expect(throws: BasaltError.self) {
            try await HFDatasetStreamer.load(
                spec,
                transport: transport,
                home: home,
                environment: [:],
                sleeper: { try await sleeps.record($0) }
            )
        }
        #expect(error?.localizedDescription.contains("HTTP 500") == true)
        #expect(transport.requests.withLock { $0.count } == 4)
        #expect(sleeps.values == [.seconds(0.5), .seconds(1.0), .seconds(2.0)])
    }

    @Test("Clamps oversized Retry-After header and parses RFC 7231 HTTP-date Retry-After")
    func retryAfterClampingAndDateParsing() {
        let huge = CorpusHTTPResponse(statusCode: 429, data: Data(), headers: ["Retry-After": "9999"])
        #expect(HFDatasetStreamer.retryDelay(for: huge, attempt: 0) == .seconds(60))
        let missing = CorpusHTTPResponse(statusCode: 429, data: Data())
        #expect(HFDatasetStreamer.retryDelay(for: missing, attempt: 1) == .seconds(1.0))
        let pastDate = CorpusHTTPResponse(statusCode: 429, data: Data(), headers: ["Retry-After": "Wed, 21 Oct 2015 07:28:00 GMT"])
        #expect(HFDatasetStreamer.retryDelay(for: pastDate, attempt: 0) == .seconds(0))
    }

    @Test(
        "Falls back to pinned Hub recursive tree and resolve .jsonl shards on HTTP 404, 422, 501, and 503 with split matching",
        arguments: [404, 422, 501, 503]
    )
    func hubFallbackByStatusCode(statusCode: Int) async throws {
        let home = makeScratchHome("fb-\(statusCode)")
        defer { try? FileManager.default.removeItem(at: home) }
        let sleeps = SleepRecorder()
        let progress = Mutex<[(Int, Int)]>([])
        let transport = SequenceCorpusTransport { request, _ in
            let url = request.url?.absoluteString ?? ""
            if url.contains("/api/datasets/acme/raw/revision/v2.0") {
                return CorpusHTTPResponse(statusCode: 200, data: revisionJSON("deadbeef01"))
            }
            if url.contains("datasets-server.huggingface.co") {
                return CorpusHTTPResponse(statusCode: statusCode, data: Data("unavailable".utf8))
            }
            if url.contains("/api/datasets/acme/raw/tree/deadbeef01?recursive=true") {
                let tree = """
                [
                  {"type":"file","path":"config.json"},
                  {"type":"file","path":"data/validation-00000.jsonl"},
                  {"type":"file","path":"data/train-00000.jsonl"},
                  {"type":"file","path":"data/train-00001.jsonl"},
                  {"type":"file","path":"../escape.jsonl"}
                ]
                """
                return CorpusHTTPResponse(statusCode: 200, data: Data(tree.utf8))
            }
            if url.contains("/resolve/deadbeef01/data/train-00000.jsonl") {
                let shard = #"{"text":"row 0"}"# + "\n" + #"{"text":"row 1"}"# + "\n"
                return CorpusHTTPResponse(statusCode: 200, data: Data(shard.utf8))
            }
            if url.contains("/resolve/deadbeef01/data/train-00001.jsonl") {
                let shard = #"{"text":"row 2"}"# + "\n" + #"{"text":"row 3"}"# + "\n"
                return CorpusHTTPResponse(statusCode: 200, data: Data(shard.utf8))
            }
            return CorpusHTTPResponse(statusCode: 404, data: Data("unexpected \(url)".utf8))
        }
        var spec = CorpusSourceSpec(source: "hf:acme/raw", subset: "default", split: "train", maxRows: 2)
        spec.revision = "v2.0"
        spec.offset = 1
        let fetched = try await HFDatasetStreamer.load(
            spec,
            transport: transport,
            home: home,
            environment: [:],
            sleeper: { try await sleeps.record($0) },
            onProgress: { done, total in progress.withLock { $0.append((done, total)) } }
        )
        #expect(fetched.rowCount == 3)
        let rows = try NemotronRowMapper.parseJSONLines(fetched.jsonl)
        #expect(rows.compactMap { $0["text"] as? String } == ["row 1", "row 2", "row 3"])
        let recordedURLs = transport.requests.withLock { $0.compactMap { $0.url?.absoluteString } }
        #expect(recordedURLs.contains { $0.contains("/api/datasets/acme/raw/revision/v2.0") })
        #expect(recordedURLs.contains { $0.contains("/api/datasets/acme/raw/tree/deadbeef01?recursive=true") })
        #expect(!recordedURLs.contains { $0.contains("validation-00000.jsonl") || $0.contains("config.json") })
        #expect(sleeps.values.count == (statusCode == 503 ? HFDatasetStreamer.maxRetries : 0))
        let reported = progress.withLock { $0 }
        #expect(!reported.isEmpty && reported.last?.0 == 3)
    }

    @Test("Hub fallback parses unlabeled top-level JSON array shards as split default and caps rows to fetch limit")
    func hubFallbackJSONArrayAndCap() async throws {
        let home = makeScratchHome("json-cap")
        defer { try? FileManager.default.removeItem(at: home) }
        let transport = SequenceCorpusTransport { request, _ in
            let url = request.url?.absoluteString ?? ""
            if url.contains("datasets-server.huggingface.co") {
                return CorpusHTTPResponse(statusCode: 404, data: Data())
            }
            if url.contains("/api/datasets/acme/arr/tree/main?recursive=true") {
                return CorpusHTTPResponse(statusCode: 200, data: Data(#"[{"type":"file","path":"samples.json"}]"#.utf8))
            }
            let items = (0 ..< 40).map { ["text": "doc \($0)"] }
            let body = try JSONSerialization.data(withJSONObject: items)
            return CorpusHTTPResponse(statusCode: 200, data: body)
        }
        let spec = CorpusSourceSpec(source: "hf:acme/arr", subset: "default", split: nil, maxRows: 2)
        let fetched = try await HFDatasetStreamer.load(spec, transport: transport, home: home, environment: [:])
        #expect(fetched.rowCount == 18)
        #expect(fetched.split == "default")
        let rows = try NemotronRowMapper.parseJSONLines(fetched.jsonl)
        #expect(rows.first?["text"] as? String == "doc 0")
        #expect(rows.last?["text"] as? String == "doc 17")
    }

    @Test("Pins requested revision to Hub SHA, verifies X-Revision, and isolates cache by resolved SHA and offset")
    func revisionPinningAndOffsetIsolation() async throws {
        let home = makeScratchHome("rev-off")
        defer { try? FileManager.default.removeItem(at: home) }
        let activeSHA = Mutex("sha-release-1")
        let transport = SequenceCorpusTransport { request, _ in
            let url = request.url?.absoluteString ?? ""
            let sha = activeSHA.withLock { $0 }
            if url.contains("/api/datasets/acme/rev/revision/refs/heads/release") {
                return CorpusHTTPResponse(statusCode: 200, data: revisionJSON(sha))
            }
            if url.contains("/splits?") {
                return CorpusHTTPResponse(
                    statusCode: 200,
                    data: Data(#"{"splits":[{"config":"cfg","split":"train"}]}"#.utf8),
                    headers: ["X-Revision": sha]
                )
            }
            let tag = sha == "sha-release-1" ? "old" : "new"
            return CorpusHTTPResponse(
                statusCode: 200,
                data: sampleRowsJSON([("Q-\(tag)", "A-\(tag)")]),
                headers: ["X-Revision": sha]
            )
        }
        var specA = CorpusSourceSpec(source: "hf:acme/rev", maxRows: 2)
        specA.revision = "refs/heads/release"
        specA.offset = 10
        let first = try await HFDatasetStreamer.load(specA, transport: transport, home: home, environment: [:])

        var specB = specA
        specB.offset = 20
        let second = try await HFDatasetStreamer.load(specB, transport: transport, home: home, environment: [:])
        #expect(first.cacheFile != second.cacheFile)

        activeSHA.withLock { $0 = "sha-release-2" }
        let moved = try await HFDatasetStreamer.load(specA, transport: transport, home: home, environment: [:])
        #expect(moved.cacheFile != first.cacheFile)
        #expect(moved.jsonl.contains("Q-new"))

        let urls = transport.requests.withLock { $0.compactMap { $0.url?.absoluteString } }
        #expect(urls.contains { $0.contains("/rows?") && $0.contains("revision=sha-release-1") && $0.contains("offset=10") })
        #expect(urls.contains { $0.contains("/splits?") && $0.contains("revision=sha-release-1") })
        #expect(urls.contains { $0.contains("/rows?") && $0.contains("revision=sha-release-2") })
    }
}

@Suite("HFDatasetStreamer Codex #7810 regression tests (H1-H4, M1)")
struct HFDatasetStreamerHardeningTests {
    @Test("H1: nonexistent revision fails closed, wrong or missing X-Revision falls back to pinned Hub SHA, mid-stream mismatch writes no cache")
    func revisionHeaderVerificationAndMidStreamFailure() async throws {
        let home = makeScratchHome("h1")
        defer { try? FileManager.default.removeItem(at: home) }

        let missingRefTransport = SequenceCorpusTransport { request, _ in
            CorpusHTTPResponse(statusCode: 404, data: Data("not found".utf8))
        }
        var badSpec = CorpusSourceSpec(source: "hf:acme/h1", subset: "default", split: "train", maxRows: 2)
        badSpec.revision = "nonexistent-deadbeef"
        await #expect(throws: BasaltError.self) {
            try await HFDatasetStreamer.load(badSpec, transport: missingRefTransport, home: home, environment: [:])
        }

        for header in [["X-Revision": "wrong-sha"], [:]] {
            let subHome = makeScratchHome("h1-fb-\(header.count)")
            defer { try? FileManager.default.removeItem(at: subHome) }
            let transport = SequenceCorpusTransport { request, _ in
                let url = request.url?.absoluteString ?? ""
                if url.contains("/revision/v1") { return CorpusHTTPResponse(statusCode: 200, data: revisionJSON("pinned-sha")) }
                if url.contains("datasets-server.huggingface.co") {
                    return CorpusHTTPResponse(statusCode: 200, data: sampleRowsJSON([("wrong", "row")]), headers: header)
                }
                if url.contains("/tree/pinned-sha?recursive=true") {
                    return CorpusHTTPResponse(statusCode: 200, data: Data(#"[{"type":"file","path":"train.jsonl"}]"#.utf8))
                }
                return CorpusHTTPResponse(statusCode: 200, data: Data(#"{"text":"pinned"}"#.utf8))
            }
            var spec = CorpusSourceSpec(source: "hf:acme/h1", subset: "default", split: "train", maxRows: 2)
            spec.revision = "v1"
            let fetched = try await HFDatasetStreamer.load(spec, transport: transport, home: subHome, environment: [:])
            #expect(fetched.jsonl.contains("pinned") && !fetched.jsonl.contains("wrong"))
        }

        let midHome = makeScratchHome("h1-mid")
        defer { try? FileManager.default.removeItem(at: midHome) }
        let pageOne = (0 ..< 100).map { ("Q\($0)", "A\($0)") }
        let midTransport = SequenceCorpusTransport { request, _ in
            let url = request.url?.absoluteString ?? ""
            if url.contains("/revision/v1") { return CorpusHTTPResponse(statusCode: 200, data: revisionJSON("pinned-sha")) }
            if url.contains("offset=0") {
                return CorpusHTTPResponse(statusCode: 200, data: sampleRowsJSON(pageOne), headers: ["X-Revision": "pinned-sha"])
            }
            return CorpusHTTPResponse(statusCode: 200, data: sampleRowsJSON([("bad", "row")]), headers: ["X-Revision": "drifted-sha"])
        }
        var midSpec = CorpusSourceSpec(source: "hf:acme/h1mid", subset: "default", split: "train", maxRows: 60)
        midSpec.revision = "v1"
        await #expect(throws: BasaltError.self) {
            try await HFDatasetStreamer.load(midSpec, transport: midTransport, home: midHome, environment: [:])
        }
        let cacheDir = midHome.appending(path: ".basalt/datasets")
        let cached = (try? FileManager.default.contentsOfDirectory(atPath: cacheDir.path)) ?? []
        #expect(cached.isEmpty)
    }

    @Test("H3: Hub tree uses recursive=true, follows trusted Link pagination to nested page 2, and rejects untrusted hosts")
    func recursiveTreePaginationAndLinkGuard() async throws {
        let home = makeScratchHome("h3")
        defer { try? FileManager.default.removeItem(at: home) }
        let transport = SequenceCorpusTransport { request, _ in
            let url = request.url?.absoluteString ?? ""
            if url.contains("datasets-server.huggingface.co") { return CorpusHTTPResponse(statusCode: 404, data: Data()) }
            if url.contains("cursor=page2") {
                return CorpusHTTPResponse(
                    statusCode: 200,
                    data: Data(#"[{"type":"file","path":"plain_text/train-00000.jsonl"}]"#.utf8)
                )
            }
            if url.contains("/tree/main?recursive=true") {
                return CorpusHTTPResponse(
                    statusCode: 200,
                    data: Data(#"[{"type":"directory","path":"plain_text"}]"#.utf8),
                    headers: ["Link": #"<https://huggingface.co/api/datasets/acme/imdb/tree/main?recursive=true&cursor=page2>; rel="next""#]
                )
            }
            return CorpusHTTPResponse(statusCode: 200, data: Data(#"{"text":"nested row"}"#.utf8))
        }
        let spec = CorpusSourceSpec(source: "hf:acme/imdb", subset: "plain_text", split: "train", maxRows: 2)
        let fetched = try await HFDatasetStreamer.load(spec, transport: transport, home: home, environment: [:])
        #expect(fetched.rowCount == 1 && fetched.subset == "plain_text" && fetched.split == "train")
        #expect(fetched.jsonl.contains("nested row"))

        let evilHome = makeScratchHome("h3-evil")
        defer { try? FileManager.default.removeItem(at: evilHome) }
        let evilTransport = SequenceCorpusTransport { request, _ in
            let url = request.url?.absoluteString ?? ""
            if url.contains("datasets-server.huggingface.co") { return CorpusHTTPResponse(statusCode: 404, data: Data()) }
            return CorpusHTTPResponse(
                statusCode: 200,
                data: Data("[]".utf8),
                headers: ["Link": #"<https://evil.example/api/datasets/acme/imdb/tree/main?cursor=2>; rel="next""#]
            )
        }
        await #expect(throws: BasaltError.self) {
            try await HFDatasetStreamer.load(spec, transport: evilTransport, home: evilHome, environment: [:])
        }
    }

    @Test("H4: streams JSONL with early stop before reading full shard and enforces byte caps for JSONL and JSON")
    func streamingEarlyStopAndByteCaps() async throws {
        let home = makeScratchHome("h4")
        defer { try? FileManager.default.removeItem(at: home) }
        let lines = (0 ..< 200).map { "{\"text\":\"row \($0)\"}" }
        let streamTransport = StreamingLinesCorpusTransport(
            responseHandler: { request in
                let url = request.url?.absoluteString ?? ""
                if url.contains("datasets-server.huggingface.co") { return CorpusHTTPResponse(statusCode: 404, data: Data()) }
                return CorpusHTTPResponse(statusCode: 200, data: Data(#"[{"type":"file","path":"train.jsonl"}]"#.utf8))
            },
            lineProvider: { request in
                request.url?.absoluteString.contains("/resolve/") == true ? lines : nil
            }
        )
        var spec = CorpusSourceSpec(source: "hf:acme/stream", subset: "default", split: "train", maxRows: 2)
        spec.offset = 3
        let fetched = try await HFDatasetStreamer.load(spec, transport: streamTransport, home: home, environment: [:])
        #expect(fetched.rowCount == 18)
        #expect(streamTransport.linesYielded.withLock { $0 } == 21)

        let capHome = makeScratchHome("h4-cap")
        defer { try? FileManager.default.removeItem(at: capHome) }
        let tinyLimits = HFDatasetStreamer.TransferLimits(maxJSONShardBytes: 32, maxJSONLStreamBytes: 40, maxLineBytes: 30)
        let hooks = HFDatasetStreamer.StreamHooks(transport: streamTransport, limits: tinyLimits)
        let errJSONL = await #expect(throws: BasaltError.self) {
            try await HFDatasetStreamer.load(spec, hooks: hooks, home: capHome, environment: [:])
        }
        #expect(errJSONL?.localizedDescription.contains("byte limit") == true)

        let bigJSONTransport = SequenceCorpusTransport { request, _ in
            let url = request.url?.absoluteString ?? ""
            if url.contains("datasets-server.huggingface.co") { return CorpusHTTPResponse(statusCode: 404, data: Data()) }
            if url.contains("/tree/") { return CorpusHTTPResponse(statusCode: 200, data: Data(#"[{"type":"file","path":"data.json"}]"#.utf8)) }
            return CorpusHTTPResponse(statusCode: 200, data: Data("[{\"text\":\"012345678901234567890123456789\"}]".utf8))
        }
        let jsonHooks = HFDatasetStreamer.StreamHooks(transport: bigJSONTransport, limits: tinyLimits)
        let jsonSpec = CorpusSourceSpec(source: "hf:acme/bigjson", subset: "default", split: nil, maxRows: 2)
        let errJSON = await #expect(throws: BasaltError.self) {
            try await HFDatasetStreamer.load(jsonSpec, hooks: jsonHooks, home: capHome, environment: [:])
        }
        #expect(errJSON?.localizedDescription.contains("byte limit") == true)
    }

    @Test("M1: malformed JSON or missing rows on page 2 throws instead of caching partial success", arguments: [true, false])
    func malformedPage2ThrowsAndWritesNoCache(malformedJSON: Bool) async throws {
        let home = makeScratchHome("m1-\(malformedJSON)")
        defer { try? FileManager.default.removeItem(at: home) }
        let pageOne = (0 ..< 100).map { ("Q\($0)", "A\($0)") }
        let transport = SequenceCorpusTransport { request, _ in
            let url = request.url?.absoluteString ?? ""
            if url.contains("offset=0") {
                return CorpusHTTPResponse(statusCode: 200, data: sampleRowsJSON(pageOne))
            }
            let body = malformedJSON ? "{not-json" : "{\"other\":[]}"
            return CorpusHTTPResponse(statusCode: 200, data: Data(body.utf8))
        }
        let spec = CorpusSourceSpec(source: "hf:acme/m1", subset: "default", split: "train", maxRows: 60)
        await #expect(throws: BasaltError.self) {
            try await HFDatasetStreamer.load(spec, transport: transport, home: home, environment: [:])
        }
        let cacheDir = home.appending(path: ".basalt/datasets")
        let cached = (try? FileManager.default.contentsOfDirectory(atPath: cacheDir.path)) ?? []
        #expect(cached.isEmpty)
    }
}

@Suite("CorpusSourceSpec validation, column overrides, raw CLM text, and CLI HF resolution (#1711)")
struct CorpusSpecColumnMappingAndCLITests {
    @Test("Validates revision, offset, and columnMapping while preserving backward-compatible Codable decoding")
    func specValidationAndCodable() throws {
        let legacyJSON = #"{"source":"hf:acme/legacy","maxRows":16,"includeReasoning":true,"seed":7}"#
        let decoded = try JSONDecoder().decode(CorpusSourceSpec.self, from: Data(legacyJSON.utf8))
        #expect(decoded.revision == nil)
        #expect(decoded.offset == 0)
        #expect(decoded.columnMapping == nil)
        try decoded.validate()

        var roundTrip = decoded
        roundTrip.revision = "main"
        roundTrip.offset = 4
        roundTrip.columnMapping = CorpusColumnMapping(prompt: "ask", response: "reply")
        let encoded = try JSONEncoder().encode(roundTrip)
        #expect(try JSONDecoder().decode(CorpusSourceSpec.self, from: encoded) == roundTrip)

        var badOffset = decoded
        badOffset.offset = -1
        #expect(throws: BasaltError.self) { try badOffset.validate() }

        var badRev = decoded
        badRev.revision = "   "
        #expect(throws: BasaltError.self) { try badRev.validate() }

        var badCol = decoded
        badCol.columnMapping = CorpusColumnMapping(text: " \n ")
        #expect(throws: BasaltError.self) { try badCol.validate() }
    }

    @Test("Applies explicit columnMapping overrides and raw single-column text CLM fallback")
    func columnMappingAndRawTextFallback() throws {
        let customPairRow: [String: Any] = ["q": "Capital of France?", "a": "<think>Paris</think>Paris."]
        let pairMap = CorpusColumnMapping(prompt: "q", response: "a")
        let mappedPair = try #require(NemotronRowMapper.normalizeRow(customPairRow, columnMapping: pairMap))
        #expect(mappedPair.contextMessages == [["role": "user", "content": "Capital of France?"]])
        #expect(mappedPair.reasoning == "Paris")
        #expect(mappedPair.answer == "Paris.")

        let promptOnlyMap = CorpusColumnMapping(prompt: "ask")
        let promptOnlyRow: [String: Any] = ["ask": "Hi", "answer": "Hello"]
        let mappedPromptOnly = try #require(NemotronRowMapper.normalizeRow(promptOnlyRow, columnMapping: promptOnlyMap))
        #expect(mappedPromptOnly.answer == "Hello")

        let customTextMap = CorpusColumnMapping(text: "body")
        let customText = try #require(NemotronRowMapper.normalizeRow(["body": "Raw document<|eot_id|>"], columnMapping: customTextMap))
        #expect(customText.contextMessages.isEmpty)
        #expect(customText.answer == "Raw document")
        #expect(NemotronRowMapper.normalizeRow(["unrelated": "value"], columnMapping: customTextMap) == nil)

        let rawCLM = try #require(NemotronRowMapper.normalizeRow(["text": "Pretrain paragraph one."]))
        #expect(rawCLM.contextMessages.isEmpty)
        #expect(rawCLM.answer == "Pretrain paragraph one.")
        #expect(NemotronRowMapper.normalizeRow(["text": "   "]) == nil)

        var spec = CorpusSourceSpec(source: "local.jsonl", maxRows: 10)
        spec.columnMapping = customTextMap
        let split = try NemotronRowMapper.prepare(
            rows: [["body": "First doc"], ["body": "Second doc"], ["body": "Third doc"], ["other": "drop"]],
            spec: spec,
            heldOutFraction: 0.3
        )
        #expect(split.rejected["unmapped"] == 1)
        #expect(split.train.count + split.heldOut.count == 3)
    }

    @Test("Wires models train HF flags into CorpusSourceSpec and validates hf: refs across CLI entrypoints")
    func cliFlagsAndResolver() async throws {
        let cmd = try TrainSubcommand.parse([
            "org/model", "--dataset", "hf:acme/corpus",
            "--revision", "dev", "--offset", "12",
            "--prompt-column", "ask", "--response-column", "reply",
        ])
        let request = cmd.buildCorpusRequest(dataset: "hf:acme/corpus", method: nil, effectiveLR: 1e-4, outputPath: nil, applyOverlay: false)
        #expect(request.corpus.revision == "dev")
        #expect(request.corpus.offset == 12)
        #expect(request.corpus.columnMapping == CorpusColumnMapping(prompt: "ask", response: "reply"))

        #expect(throws: (any Error).self) {
            _ = try TrainSubcommand.parse(["org/model", "--dataset", "hf:acme/corpus", "--offset", "-1"])
        }
        #expect(throws: (any Error).self) {
            _ = try TrainSubcommand.parse(["org/model", "--dataset", "hf:acme/corpus", "--revision", "  "])
        }
        #expect(throws: (any Error).self) {
            _ = try TrainSubcommand.parse(["org/model", "--dataset", "hf:acme/corpus", "--text-column", " "])
        }
        _ = try TrainSubcommand.parse(["org/model", "--dataset", "hf:acme/corpus", "--data-valuation"])
        #expect(throws: (any Error).self) {
            _ = try TrainSubcommand.parse(["org/model", "--dataset", "nemotron:math", "--data-valuation"])
        }
        _ = try TrainSubcommand.parse(["org/model", "--dpo-pairs", "hf:acme/pairs"])
        _ = try TrainSubcommand.parse(["org/model", "--kto-data", "hf:acme/kto"])
        _ = try TrainSubcommand.parse(["org/model", "--sarm-pairs", "hf:acme/sarm"])
        _ = try DataValueSubcommand.parseAsRoot(["org/model", "--dataset", "hf:acme/val"])
        _ = try TrainJepaSubcommand.parse(["org/model", "--dataset", "hf:acme/views"])

        let home = makeScratchHome("resolver")
        defer { try? FileManager.default.removeItem(at: home) }
        let transport = SequenceCorpusTransport { request, _ in
            let url = request.url?.absoluteString ?? ""
            if url.contains("/splits?") {
                return CorpusHTTPResponse(statusCode: 200, data: Data(#"{"splits":[{"config":"default","split":"train"}]}"#.utf8))
            }
            return CorpusHTTPResponse(statusCode: 200, data: sampleRowsJSON([("P1", "R1"), ("P2", "R2")]))
        }
        let ctx = HFDatasetFetchContext(transport: transport, home: home, environment: [:])
        let localUntouched = try await HFDatasetCLIResolver.resolvePathIfHF("/tmp/local-corpus.jsonl", context: ctx)
        #expect(localUntouched == "/tmp/local-corpus.jsonl")
        #expect(transport.requests.withLock { $0.isEmpty })

        let resolved = try await HFDatasetCLIResolver.resolvePathIfHF("hf:acme/pairs", context: ctx)
        #expect(FileManager.default.fileExists(atPath: resolved))
        #expect(resolved.hasSuffix(".jsonl"))
    }
}

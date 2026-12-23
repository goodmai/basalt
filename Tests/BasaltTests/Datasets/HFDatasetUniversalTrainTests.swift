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
        "Falls back to Hub tree and resolve .jsonl shards on HTTP 404, 422, 501, and 503 with split matching",
        arguments: [404, 422, 501, 503]
    )
    func hubFallbackByStatusCode(statusCode: Int) async throws {
        let home = makeScratchHome("fb-\(statusCode)")
        defer { try? FileManager.default.removeItem(at: home) }
        let sleeps = SleepRecorder()
        let progress = Mutex<[(Int, Int)]>([])
        let transport = SequenceCorpusTransport { request, _ in
            let url = request.url?.absoluteString ?? ""
            if url.contains("datasets-server.huggingface.co") {
                return CorpusHTTPResponse(statusCode: statusCode, data: Data("unavailable".utf8))
            }
            if url.contains("/api/datasets/acme/raw/tree/v2.0") {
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
            if url.contains("/resolve/v2.0/data/train-00000.jsonl") {
                let shard = #"{"text":"row 0"}"# + "\n" + #"{"text":"row 1"}"# + "\n"
                return CorpusHTTPResponse(statusCode: 200, data: Data(shard.utf8))
            }
            if url.contains("/resolve/v2.0/data/train-00001.jsonl") {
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
        #expect(recordedURLs.contains { $0.contains("/api/datasets/acme/raw/tree/v2.0") })
        #expect(!recordedURLs.contains { $0.contains("validation-00000.jsonl") || $0.contains("config.json") })
        #expect(sleeps.values.count == (statusCode == 503 ? HFDatasetStreamer.maxRetries : 0))
        let reported = progress.withLock { $0 }
        #expect(!reported.isEmpty && reported.last?.0 == 3)
    }

    @Test("Hub fallback parses top-level JSON array shards and caps rows to fetch limit")
    func hubFallbackJSONArrayAndCap() async throws {
        let home = makeScratchHome("json-cap")
        defer { try? FileManager.default.removeItem(at: home) }
        let transport = SequenceCorpusTransport { request, _ in
            let url = request.url?.absoluteString ?? ""
            if url.contains("datasets-server.huggingface.co") {
                return CorpusHTTPResponse(statusCode: 404, data: Data())
            }
            if url.contains("/api/datasets/acme/arr/tree/main") {
                return CorpusHTTPResponse(statusCode: 200, data: Data(#"[{"type":"file","path":"samples.json"}]"#.utf8))
            }
            let items = (0 ..< 40).map { ["text": "doc \($0)"] }
            let body = try JSONSerialization.data(withJSONObject: items)
            return CorpusHTTPResponse(statusCode: 200, data: body)
        }
        let spec = CorpusSourceSpec(source: "hf:acme/arr", subset: "default", split: "train", maxRows: 2)
        let fetched = try await HFDatasetStreamer.load(spec, transport: transport, home: home, environment: [:])
        #expect(fetched.rowCount == 18)
        let rows = try NemotronRowMapper.parseJSONLines(fetched.jsonl)
        #expect(rows.first?["text"] as? String == "doc 0")
        #expect(rows.last?["text"] as? String == "doc 17")
    }

    @Test("Propagates revision and offset to datasets-server and isolates cache entries")
    func revisionAndOffsetPropagation() async throws {
        let home = makeScratchHome("rev-off")
        defer { try? FileManager.default.removeItem(at: home) }
        let transport = SequenceCorpusTransport { request, _ in
            let url = request.url?.absoluteString ?? ""
            if url.contains("/splits?") {
                return CorpusHTTPResponse(statusCode: 200, data: Data(#"{"splits":[{"config":"cfg","split":"train"}]}"#.utf8))
            }
            return CorpusHTTPResponse(statusCode: 200, data: sampleRowsJSON([("Q10", "A10"), ("Q11", "A11")]))
        }
        var specA = CorpusSourceSpec(source: "hf:acme/rev", maxRows: 2)
        specA.revision = "refs/heads/release"
        specA.offset = 10
        let first = try await HFDatasetStreamer.load(specA, transport: transport, home: home, environment: [:])

        var specB = specA
        specB.offset = 20
        let second = try await HFDatasetStreamer.load(specB, transport: transport, home: home, environment: [:])

        #expect(first.cacheFile != second.cacheFile)
        let urls = transport.requests.withLock { $0.compactMap { $0.url?.absoluteString } }
        let firstRowsURL = try #require(urls.first { $0.contains("/rows?") && $0.contains("offset=10") })
        #expect(firstRowsURL.contains("revision=refs/heads/release"))
        #expect(urls.contains { $0.contains("/splits?") && $0.contains("revision=refs/heads/release") })
        #expect(urls.contains { $0.contains("/rows?") && $0.contains("offset=20") })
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

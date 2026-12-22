import Foundation
import Testing
@testable import BasaltCore
@testable import BasaltServer

@Suite("A scored frontier includes only comparable measurements")
struct BenchmarkFrontierTests {
    struct Fixture {
        var adapter: String?
        var revision = String(repeating: "a", count: 40)
        var variant = "4bit"
        var correct: Int? = 1
        var total = 2
        var seconds: Double? = 1
        var peak: Int? = 100
        var parameters = String(repeating: "1", count: 64)
        var corpus = String(repeating: "2", count: 64)
        var scorer = "exact-stop-v1"
        var cache = "fresh:default"
        var device = "M4"
        var window = BenchmarkEvidence.measuredWindow

        var checkpoint: BenchmarkCheckpoint? {
            BenchmarkCheckpoint(snapshot: URL(fileURLWithPath: "/private/models--org--model/snapshots/\(revision)/\(variant)"))
        }

        var evidence: BenchmarkEvidence {
            BenchmarkEvidence(
                checkpoint: checkpoint, adapter: adapter, cachePolicy: cache, parameterFingerprint: parameters,
                corpusFingerprint: corpus, scorerRevision: scorer, device: device, timingWindow: window,
                correct: correct, total: total, completionTokens: 10, generationSeconds: seconds, peakBytes: peak
            )
        }
    }

    private var admission: BenchmarkAdmission? {
        let request = GenerationRequest(prompt: "fixture", maxTokens: 32).withOrigin(BenchmarkScoring.origin)
        return BenchmarkAdmission(request, model: "org/model", epoch: 1)
    }

    private func row(_ id: String, edit: (inout Fixture) -> Void = { _ in }) -> BenchmarkFrontier.Row {
        var fixture = Fixture()
        edit(&fixture)
        let evidence = fixture.evidence
        let execution = BenchmarkExecution(
            requestedModel: nil, contextLength: 4096, iterations: 1, admission: admission,
            measuredCache: false, measurement: evidence
        )
        return (id, "accuracy", execution, evidence)
    }

    @Test("Exact ties, dominated ties, a memory-only loss and independent tradeoffs have a stable order")
    func dominance() {
        let a = row("A")
        let rows = [
            row("F") { $0.peak = 101 }, row("E") { $0.correct = 2; $0.seconds = 2 },
            row("D") { $0.seconds = 0.5; $0.correct = 0 }, row("C") { $0.peak = 101 },
            row("B") { $0.variant = "8bit" }, a,
        ]
        let points = BenchmarkFrontier.classify(rows, against: a)
        #expect(points == BenchmarkFrontier.classify(Array(rows.reversed()), against: a))
        #expect(points.map(\.id) == ["A", "B", "C", "D", "E", "F"])
        #expect(points.map(\.status) == [.frontier, .frontier, .dominated, .frontier, .frontier, .dominated])
        #expect(points.map(\.tiedWith) == [["B"], ["A"], ["F"], [], [], ["C"]])
        #expect(points.map(\.dominatedBy) == [[], [], ["A", "B"], [], [], ["A", "B"]])
        #expect(points.map(\.quality) == [0.5, 0.5, 0.5, 0, 1, 0.5])
        #expect(points.map(\.tokensPerSecond) == [10, 10, 10, 20, 5, 10])
        #expect(points.map(\.peakBytes) == [100, 100, 101, 100, 100, 101])
        let near = row("G") { $0.seconds = Double(1).nextUp }
        #expect(BenchmarkFrontier.classify([near, a], against: a).last?.dominatedBy == ["A"])
    }

    @Test("Invalid rows keep their available raw numbers without competing")
    func unavailable() {
        let a = row("A")
        let cases: [(BenchmarkFrontier.Row, BenchmarkFrontier.Reason)] = [
            (row("B") { $0.correct = nil }, .score), (row("B") { $0.total = 0 }, .score),
            (row("B") { $0.correct = 3 }, .score), (row("B") { $0.total = 3 }, .workload),
            (row("B") { $0.seconds = 0 }, .timing), (row("B") { $0.seconds = .nan }, .timing),
            (row("B") { $0.seconds = .leastNonzeroMagnitude }, .timing),
            (row("B") { $0.peak = nil }, .memory), (row("B") { $0.peak = 0 }, .memory),
            (row("B") { $0.revision = "main" }, .identity),
            (row("B") { $0.window = "estimated" }, .timing),
            (row("B") { $0.parameters = "" }, .identity),
        ]
        for (invalid, reason) in cases {
            let pair = BenchmarkFrontier.classify([a, invalid], against: a)
            #expect(pair.map(\.status) == [.unpaired, .incomplete])
            #expect(pair.last?.reason == reason)
            #expect(BenchmarkFrontier.classify([invalid, a], against: invalid).first?.reason == .reference)
        }
    }

    @Test("One changed protocol field excludes a point without hiding its measurements")
    func differentConditions() {
        let a = row("A")
        let cases: [(BenchmarkFrontier.Row, BenchmarkFrontier.Reason)] = [
            (row("B") { $0.revision = String(repeating: "b", count: 40) }, .revision),
            (row("B") { $0.scorer = "different" }, .workload), (row("B") { $0.cache = "reuse" }, .workload),
            (row("B") { $0.device = "other" }, .device),
            (row("B") { $0.parameters = String(repeating: "3", count: 64) }, .workload),
            (row("B") { $0.corpus = String(repeating: "4", count: 64) }, .workload),
        ]
        for (b, reason) in cases {
            let pair = BenchmarkFrontier.classify([a, b], against: a)
            #expect(pair.last?.status == .incompatible)
            #expect(pair.last?.reason == reason)
            #expect(pair.last?.quality == 0.5)
            #expect(pair.last?.peakBytes == 100)
            #expect(pair.last?.tiedWith == [])
        }
    }

    private func response(
        _ text: String, peak: Int, end: GenerationResponse.FinishReason = .stop,
        duration: Double = 0.0002, cached: Int = 0, tool: Bool = false
    ) -> GenerationResponse {
        var response = GenerationResponse(
            generatedText: text, promptTokens: 12, cachedPromptTokens: cached, completionTokens: 5, tokensPerSecond: 100,
            generationTime: duration, timeToFirstToken: 0.0001,
            memory: .init(peakBytes: 9999, activeBytes: 1, cacheBytes: 1), finishReason: end,
            toolCalls: tool ? [ToolCallOutput(id: "a", name: "test", arguments: "{}")] : nil
        )
        response.benchmarkProbe = BenchmarkProbe(
            checkpoint: Fixture().checkpoint, adapter: nil, cachePolicy: "fresh:default",
            parameters: "fixture", peakBytes: peak
        )
        return response
    }

    @Test("Only complete answers earn credit and a previous process peak is never inherited")
    func scoring() throws {
        var scores = BenchmarkScoring()
        scores.record("391", response: response("391", peak: 115, end: .length))
        scores.record("yes", response: response(" YES\n", peak: 100))
        let data = try BenchmarkEvidence(scores, completionTokens: 10, admission: admission, device: "M4", isolated: true)
        #expect(data.correct == 1 && data.total == 2)
        #expect(data.peakBytes == 115)
        #expect(data.generationSeconds == 0.0004)
        #expect(data.checkpoint?.parent == "org/model")
        #expect(data.checkpoint?.variant == "4bit")
        #expect(data.parameterFingerprint?.count == 64 && data.corpusFingerprint.count == 64)
        let shared = try BenchmarkEvidence(scores, completionTokens: 10, admission: admission, device: "M4", isolated: false)
        #expect(shared.peakBytes == nil)
        scores.record("391", response: response("391 + 1", peak: 75))
        var missing = response("incorrect", peak: 50)
        missing.benchmarkProbe = nil
        scores.record("yes", response: missing)
        let mixed = try BenchmarkEvidence(scores, completionTokens: 20, admission: admission, device: "M4", isolated: true)
        #expect(mixed.correct == 1 && mixed.total == 4)
        #expect(mixed.peakBytes == nil && mixed.checkpoint == nil)
    }

    @Test("Adapter admission rejects paths and incompatible suites")
    func adapterValidation() throws {
        for (json, valid) in [
            (#"{"suite":"accuracy","adapter":"history"}"#, true),
            (#"{"suite":"accuracy","adapter":"../private"}"#, false),
            (#"{"suite":"throughput","adapter":"history"}"#, false),
        ] {
            let request = try JSONDecoder().decode(WebAdminBenchmarkRequest.self, from: Data(json.utf8))
            #expect(request.validate().isEmpty == valid)
        }
    }

    @Test("Older history has no implicit score or frontier")
    func legacy() throws {
        let payload = Data(#"{"session":"s","runs":[{"id":"a","timestamp":0,"suite":"accuracy","model":"m","accuracy_score":1}],"comparison":{"metrics":[]}}"#.utf8)
        let old = try JSONDecoder().decode(BenchmarkHistory.self, from: payload)
        #expect(old.runs.first?.measurement == nil)
        #expect(old.comparison?.frontier == nil)
    }
}

extension BenchmarkFrontierTests {
    @Test("HF names preserve repository separators and only supported quantization directories")
    func checkpoints() throws {
        let root = "/tmp/models--org--name--v2/snapshots/"
        let revision = String(repeating: "a", count: 40)
        let path = root + revision
        let base = try #require(BenchmarkCheckpoint(snapshot: URL(fileURLWithPath: path)))
        #expect(base.parent == "org/name--v2" && base.variant == nil)
        for folder in ModelCache.quantFolders {
            let item = try #require(BenchmarkCheckpoint(snapshot: URL(fileURLWithPath: path + "/" + folder)))
            #expect(item.parent == base.parent && item.variant == folder && item.modelRevision == revision)
        }
        let invalid = [
            root + revision.uppercased(), root + "main", path + "/unsupported", path + "/4bit/8bit",
            "/tmp/org--name/snapshots/" + revision, "/tmp/models--org/snapshots/" + revision,
            "/tmp/models--hf_raw--m/snapshots/" + revision, "/tmp/models--org--sk-fake/snapshots/" + revision,
        ]
        for value in invalid { #expect(BenchmarkCheckpoint(snapshot: URL(fileURLWithPath: value)) == nil) }
    }

    @Test("Tool calls and degeneracy earn no credit, cache reuse and modifications invalidate evidence")
    func rejectedScores() throws {
        var scores = BenchmarkScoring()
        scores.record("yes", response: response("yes", peak: 11, tool: true))
        let repeated = response("391", peak: 12).reporting(degenerate: .repeatedToken, draftSource: nil)
        scores.record("391", response: repeated)
        let first = try BenchmarkEvidence(scores, completionTokens: 10, admission: admission, device: "M4", isolated: true)
        #expect(first.correct == 0 && first.total == 2 && first.peakBytes == 12)
        for bad in [
            response("yes", peak: 9, cached: 1),
            response("yes", peak: 9).reporting(degenerate: nil, draftSource: nil, modelModified: true),
        ] {
            var copy = scores
            copy.record("yes", response: bad)
            let data = try BenchmarkEvidence(copy, completionTokens: 15, admission: admission, device: "M4", isolated: true)
            #expect(data.parameterFingerprint == nil && data.peakBytes == nil)
        }
        scores.record("391", response: response("391", peak: 12, duration: .infinity))
        let invalid = try BenchmarkEvidence(scores, completionTokens: 15, admission: admission, device: "M4", isolated: true)
        #expect(invalid.generationSeconds == nil)
    }

    @Test("Unknown timing protocols invalidate both window-dependent coordinates")
    func wrongWindow() throws {
        let baseline = row("A") { $0.seconds = 0.0004 }
        let other = row("B") { $0.window = "per-decode" }
        let points = BenchmarkFrontier.classify([other, baseline], against: baseline)
        let point = try #require(points.last)
        #expect(points.first?.tokensPerSecond == 25_000)
        #expect(point.reason == .timing && point.status == .incomplete)
        #expect(point.tokensPerSecond == nil && point.peakBytes == nil && point.quality == 0.5)
        #expect(point.dominatedBy.isEmpty && point.tiedWith.isEmpty)
    }

    @Test("Hardware identity requires a chip, GPU and positive physical memory")
    func hardware() {
        func identity(_ bytes: Int64, chip: String = "M4", gpu: String = "Metal") -> String? {
            WebAdminHardwareSnapshot(
                physicalMemoryBytes: bytes, recommendedWorkingSetBytes: 8, availableMemoryBytes: 8,
                wiredLimitMB: 0, gpu: .init(chipModel: chip, gpuName: gpu)
            ).benchmarkDevice
        }
        #expect(identity(8) == "M4/Metal/8")
        #expect(identity(0) == nil)
        #expect(identity(8, chip: " unknown ") == nil)
        #expect(identity(8, gpu: " ") == nil)
    }

    @Test("Validation rejects invalid adapters and enforces inclusive benchmark limits")
    func limits() throws {
        for name in ["", "  ", "org/path", "sk-fake", "a\\b", String(repeating: "x", count: 193)] {
            let input = try JSONEncoder().encode(["suite": "accuracy", "adapter": name])
            let request = try JSONDecoder().decode(WebAdminBenchmarkRequest.self, from: input)
            #expect(request.validate().map(\.field) == ["adapter"])
        }
        for (limit, context, count, valid) in [(1, 64, 1, true), (4096, 131072, 10, true), (0, 63, 0, false), (4097, 131073, 11, false)] {
            let request = WebAdminBenchmarkRequest(
                suite: .accuracy, model: nil, maxTokens: limit, contextLength: context, iterations: count, adapter: "history"
            )
            #expect(request.validate().map(\.field) == (valid ? [] : ["max_tokens", "context_length", "iterations"]))
        }
    }

    @Test("Invalid pairs and unmeasured suites have no frontier, invalid peers cannot dominate")
    func eligibility() throws {
        func report(_ id: String, suite: WebAdminBenchmarkSuite = .accuracy, speed: Double = 1) -> WebAdminBenchmarkReport {
            let source = row(id)
            var run = WebAdminBenchmarkReport(
                id: id, suite: suite, model: "fixture", timestamp: 0, prefillTPS: speed,
                decodeTPS: 10, ttftMs: 1, prefixHitRatio: 0, accuracyScore: nil, samples: []
            )
            run.execution = source.execution
            return run
        }
        for suite in WebAdminBenchmarkSuite.allCases {
            let a = report("A", suite: suite)
            let b = report("B", suite: suite)
            #expect(a.compare(to: b).frontier == nil)
        }
        var a = report("A")
        var b = report("B")
        var bad = report("C", speed: .nan)
        a.measurement = row("A").measurement
        b.measurement = row("B").measurement
        bad.measurement = row("C") { $0.correct = 2 }.measurement
        let rejected = a.compare(to: bad)
        #expect(rejected.reason == .invalid && rejected.frontier == nil && rejected.metrics.isEmpty)
        #expect(bad.compare(to: b).frontier == nil)
        let valid = try #require(a.compare(to: b, among: [a, bad, b]).frontier)
        #expect(valid.map(\.status) == [.frontier, .frontier, .incomplete])
        #expect(valid.last?.quality == nil && valid.last?.tokensPerSecond == nil && valid.last?.peakBytes == nil)
        #expect(valid.first?.dominatedBy == [] && valid.first?.tiedWith == ["B"])
    }
}

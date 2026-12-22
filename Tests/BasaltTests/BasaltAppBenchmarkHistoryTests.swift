import Foundation
import JavaScriptCore
import Testing
@testable import BasaltApp
@testable import BasaltAppCore
@testable import BasaltCore
@testable import BasaltServer

@Suite("Admin benchmark history and workspace comparison")
struct BasaltAppBenchmarkHistoryTests {
    private static func report(
        _ model: String, speed: Double, latency: Double, hits: Double, iterations: Int = 1, measured: Bool = true
    ) -> WebAdminBenchmarkReport {
        let request = GenerationRequest(prompt: "fixture", maxTokens: 32)
            .withOrigin(RequestOrigin(source: "benchmark", endpoint: "/admin/api/benchmarks/run", stream: false))
        let admission = BenchmarkAdmission(request, model: model, epoch: 1)
        var row = WebAdminBenchmarkReport(
            id: model, suite: .accuracy, model: model, timestamp: 100, prefillTPS: speed,
            decodeTPS: speed, ttftMs: latency, prefixHitRatio: hits, accuracyScore: 0.5, samples: []
        )
        row.execution = BenchmarkExecution(
            requestedModel: "requested", contextLength: 4096, iterations: iterations, admission: admission, measuredCache: measured
        )
        return row
    }

    private static var baseline: WebAdminBenchmarkReport {
        report("org/a", speed: 20, latency: 400, hits: 0.25)
    }

    @Test(arguments: [0.0, 15, 20, 25])
    func signedAbsoluteChanges(speed: Double) throws {
        let next = Self.report("org/b", speed: speed, latency: 350, hits: 0.5)
        let pair = Self.baseline.compare(to: next)
        #expect(pair.reason == nil)
        #expect(pair.metrics.map(\.kind) == [.prefill, .decode, .latency, .cache, .nonempty])
        #expect(pair.metrics.map(\.delta) == [speed - 20, speed - 20, -50, 25, 0])
        #expect(next.compare(to: Self.baseline).metrics.first?.delta == 20 - speed)
        #expect(next.execution?.requestedModel == "requested")
        #expect(next.execution?.runtimeModel == "org/b")
    }

    @Test
    func incompatibleRunsPreserveRawValues() throws {
        let row = Self.report("org/b", speed: 25, latency: 350, hits: 0, iterations: 2)
        let pair = Self.baseline.compare(to: row)
        #expect(pair.reason == .workload)
        #expect(pair.metrics.first?.candidate == 25)
        #expect(pair.metrics.allSatisfy { $0.delta == nil })
        let unmeasured = Self.report("org/b", speed: 25, latency: 350, hits: 0, measured: false)
        let cache = try #require(Self.baseline.compare(to: unmeasured).metrics.first { $0.kind == .cache })
        #expect(cache.candidate == nil && cache.delta == nil)
        var legacy = row
        legacy.execution = nil
        let restored = try JSONDecoder().decode(WebAdminBenchmarkReport.self, from: JSONEncoder().encode(legacy))
        #expect(Self.baseline.compare(to: restored).reason == .identity)
    }

    @Test(arguments: [-1.0, 1.1, .nan, .infinity])
    func invalidRatio(_ hits: Double) {
        let invalid = Self.report("org/a", speed: 20, latency: 400, hits: hits)
        #expect(Self.baseline.compare(to: invalid).reason == .invalid)
    }

    @Test(arguments: ["", ".", "..", "/private/models", "../weights", "a/b/c", "file:///tmp/a", "org/name?key=abc"])
    func privateOrInvalidName(_ name: String) {
        #expect(BenchmarkAdmission.identifier(name) == nil)
    }

    @Test
    func localLoadIdentityDoesNotExposePaths() throws {
        let request = GenerationRequest(prompt: "fixture", maxTokens: 32)
        #expect(BenchmarkAdmission(request, model: "org/mock", epoch: 1) == nil)
        let benchmark = request.withOrigin(RequestOrigin(source: "benchmark", endpoint: "/admin/api/benchmarks/run", stream: false))
        let first = try #require(BenchmarkAdmission(benchmark, model: "/local/weights", epoch: 3))
        let second = try #require(BenchmarkAdmission(benchmark, model: "", epoch: 4))
        #expect(first.model == "local@3" && second.model == "local@4")
        #expect(BenchmarkAdmission(benchmark, model: "", epoch: 0) == nil)
    }

    private static func snapshot(
        _ session: String = "current", second: Bool = true, measured: Bool = false
    ) throws -> BenchmarkHistory {
        var rows = second ? [baseline, report("org/b", speed: 25, latency: 350, hits: 0.5)] : [baseline]
        if measured {
            rows.append(report("local", speed: 10, latency: 300, hits: 0))
            for index in rows.indices {
                var fixture = BenchmarkFrontierTests.Fixture()
                if index == 1 { fixture.correct = 2 }
                if index == 2 {
                    fixture.revision = "unknown"
                    fixture.adapter = "history@sha256:" + String(repeating: "a", count: 64)
                }
                let request = GenerationRequest(prompt: "fixture", maxTokens: 32).withOrigin(BenchmarkScoring.origin)
                rows[index].measurement = fixture.evidence
                rows[index].execution = BenchmarkExecution(
                    requestedModel: nil, contextLength: 4096, iterations: 1,
                    admission: BenchmarkAdmission(request, model: rows[index].model, epoch: 1),
                    measuredCache: false, measurement: fixture.evidence
                )
            }
        }
        struct Payload: Encodable {
            let session: String
            let runs: [WebAdminBenchmarkReport]
            let comparison: BenchmarkHistory.Comparison?
        }
        let comparison = second ? rows[0].compare(to: rows[1], among: rows) : nil
        let payload = Payload(session: session, runs: rows, comparison: comparison)
        return try JSONDecoder().decode(BenchmarkHistory.self, from: JSONEncoder().encode(payload))
    }

    @MainActor static func populated(measured: Bool = false) async throws -> BenchmarkHistoryModel {
        let current = try snapshot(measured: measured)
        let model = BenchmarkHistoryModel()
        await model.refresh { _ in current }
        model.choose(\.baseline, id: "org/a")
        model.choose(\.candidate, id: "org/b")
        await model.refresh { _ in current }
        try #require(model.comparison?.metrics.count == 5)
        return model
    }

    @Test
    func sessionAndEviction() throws {
        let history = try Self.snapshot()
        var selection = HistorySelection()
        selection.reconcile(history)
        selection.baseline = history.runs[0]
        selection.candidate = history.runs[1]
        let request = selection.request(.loopback(port: 8081, token: "fixture"))
        #expect(request.httpMethod == "GET" && request.httpBody == nil)
        #expect(request.value(forHTTPHeaderField: "Authorization") == "Bearer fixture")
        #expect(request.url?.path == "/admin/api/benchmarks")
        #expect(request.url?.query?.contains("session=current") == true)
        selection.reconcile(try Self.snapshot(second: false))
        #expect(selection.baseline != nil && selection.candidate == nil)
        selection.reconcile(try Self.snapshot("restarted"))
        #expect(selection.baseline == nil)
    }

    @Test @MainActor
    func languageChangeDuringRefresh() throws {
        let context = try #require(JSContext())
        context.evaluateScript(#"""
        const nodes = {};
        const document = {documentElement: {lang: 'en'}, getElementById(id) {
            return nodes[id] ??= {value: '', open: true, replaceChildren() { this.textContent = ''; }, add() {}};
        }};
        class Option {}
        class URLSearchParams { set() {} }
        const apiFetch = () => new Promise(() => {});
        const i18nCatalog = {en: {'history.identity': 'old'}, ru: {'history.identity': 'старый', 'history.choose': 'выбрать'}};
        """#)
        context.evaluateScript(WebAdminAssets.historyJS)
        let result = context.evaluateScript(#"""
        const runs = ['A', 'B', 'C'].map((id, timestamp) => ({id, timestamp}));
        historyData = {session: 'session', runs, comparison: {reason: 'identity', metrics: []}};
        const out = document.getElementById('history-comparison');
        historySelectors.forEach((select, i) => select.value = runKey(runs[i]));
        renderHistory();
        const first = out.textContent;
        historySelectors[1].value = runKey(runs[2]);
        refreshHistory();
        document.documentElement.lang = 'ru';
        renderHistory();
        [first, out.textContent].join(' ');
        """#)
        #expect(context.exception == nil)
        #expect(result?.toString() == "old выбрать")
    }

    @Test @MainActor
    func staleResponseAndLostAccess() async throws {
        let model = BenchmarkHistoryModel()
        let current = try Self.snapshot()
        let previous = try Self.snapshot("old", second: false)
        await model.refresh { _ in
            await model.refresh { _ in current }
            return previous
        }
        #expect(model.runs == current.runs)
        model.choose(\.baseline, id: "org/a")
        model.choose(\.candidate, id: "org/b")
        #expect(model.selection.isPair)
        await model.refresh { _ in throw URLError(.userAuthenticationRequired) }
        #expect(model.failure == .access)
        #expect(model.runs.isEmpty && !model.selection.isPair)
        await model.refresh { _ in throw URLError(.notConnectedToInternet) }
        #expect(model.failure == .offline)
    }
}

extension BasaltAppBenchmarkHistoryTests {
    @Test @MainActor
    func localAdapterAndDominance() async throws {
        let history = try await Self.populated(measured: true)
        let evidence = try #require(history.runs.first { $0.id == "local" }?.measurement)
        #expect(evidence.checkpoint == nil)
        #expect(evidence.historyProvenance == "history@sha256:" + String(repeating: "a", count: 64))
        let points = try #require(history.comparison?.frontier)
        #expect(points.first { $0.id == "org/a" }?.dominatedBy == ["org/b"])
        #expect(points.first { $0.id == "local" }?.reason == .identity)
    }

    @Test @MainActor
    func localizedFrontierSurvivesIncompleteRuns() throws {
        let context = try #require(JSContext())
        let translations = ["en": WebAdminI18n.historyEnglish, "ru": WebAdminI18n.historyRussian]
        let json = String(decoding: try JSONEncoder().encode(translations), as: UTF8.self)
        context.evaluateScript("const i18nCatalog = " + json + ";")
        context.evaluateScript(Self.dom)
        context.evaluateScript(WebAdminAssets.historyJS)
        let result = context.evaluateScript(Self.render)
        try #require(context.exception == nil)
        let rows = try #require(result?.toArray() as? [String])
        try #require(rows.count == 6)
        #expect(rows[0].contains("Exact answers —") && rows[0].contains("Incomplete measurement"))
        #expect(rows[1].contains("Exact answers 0/2") && rows[1].contains("Dominated by A, C"))
        #expect(rows[1].contains("Tied with D") && rows[1].contains("<adapter>"))
        #expect(rows[1].contains("12.346") && rows[1].contains("1,234,567"))
        #expect(rows[2].contains("Exact answers —"))
        #expect(rows[3].contains("Точные ответы —"))
        #expect(rows[4].contains("Уступает A, C") && rows[4].contains("12,346"))
        #expect(rows.allSatisfy { !$0.contains(" ·  · ") && !$0.hasSuffix(" · ") })
        for values in translations.values {
            #expect(values["history.decode"] != values["history.frontier.rate"])
        }
    }

    private static let dom = #"""
    function node() {
      return {children: [], value: "", textContent: "", add() {},
        append(...items) { this.children.push(...items); },
        replaceChildren() { this.children = []; this.textContent = ""; },
        set innerHTML(value) { throw new Error(value); }};
    }
    const nodes = {};
    const document = {documentElement: {lang: "en"}, createElement: node,
      getElementById(id) { return nodes[id] ??= node(); }};
    class Option {}
    """#

    private static let render = #"""
    const runs = [
      {id: "A", timestamp: 0},
      {id: "B", timestamp: 1, measurement: {correct: 0, total: 2, adapter: "<adapter>"}},
      {id: "C", timestamp: 2, measurement: {correct: 0, total: 0}}
    ];
    const frontier = [
      {id: "A", quality: 1, status: "dominated", dominated_by: "invalid", tied_with: {}},
      {id: "B", quality: 0, status: "dominated", dominated_by: ["A", "C"], tied_with: ["D"],
       tokens_per_second: 12.345678, peak_bytes: 1234567},
      {id: "C", quality: 1, status: "incomplete", reason: "score"}, null
    ];
    historyData = {runs, comparison: {metrics: [], frontier}};
    historySelectors.forEach((select, i) => select.value = runKey(runs[i]));
    const out = document.getElementById("history-comparison");
    const rows = [];
    for (const lang of ["en", "ru"]) {
      document.documentElement.lang = lang;
      renderHistory();
      rows.push(...out.children[1].children.map(item => item.textContent));
    }
    historyData.comparison.reason = "invalid";
    renderHistory();
    if (out.children.length) throw new Error("invalid pair rendered a frontier");
    rows;
    """#
}

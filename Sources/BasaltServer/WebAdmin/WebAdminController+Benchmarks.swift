import Foundation
import Hummingbird
import HTTPTypes
import BasaltCore

extension WebAdminController {
    @Sendable
    func runBenchmark(request: Request, context: BasicRequestContext) async throws -> Response {
        let data: Data
        do {
            data = try await Self.collectJSONBody(request)
        } catch let failure as WebAdminBodyFailure {
            return failure.response(path: "/admin/api/benchmarks/run")
        }
        let benchReq: WebAdminBenchmarkRequest
        do {
            benchReq = try JSONDecoder().decode(WebAdminBenchmarkRequest.self, from: data)
        } catch {
            return ProviderErrorResponse.response(status: .badRequest, message: "Invalid benchmark request JSON.", path: "/admin/api/benchmarks/run")
        }
        let errors = benchReq.validate()
        guard errors.isEmpty else {
            return try Self.validationErrorResponse(message: "Invalid benchmark parameters.", errors: errors)
        }
        let report: WebAdminBenchmarkReport
        do {
            report = try await executeBenchmarkSuite(benchReq)
        } catch {
            return ProviderErrorResponse.response(for: error, path: "/admin/api/benchmarks/run")
        }
        let response = try Self.jsonResponse(.ok, report, cacheControl: "no-store")
        await state.recordBenchmark(report)
        return response
    }

    private struct BenchmarkAccumulator {
        var samples: [WebAdminBenchmarkSample] = []
        var promptTokens = 0
        var completionTokens = 0
        var durationSeconds = 0.0
        var ttftSeconds = 0.0
        var cacheHits = 0
        var passedCount = 0
        var scores = BenchmarkScoring()
        var admission: BenchmarkAdmission?
        var measuredCache = true

        mutating func add(name: String, response: GenerationResponse) {
            if samples.isEmpty { admission = response.benchmarkAdmission }
            if admission != response.benchmarkAdmission { admission = nil }
            if response.cacheTelemetry == nil { measuredCache = false }
            let ok = !response.generatedText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
            if ok { passedCount += 1 }
            if (response.cacheTelemetry?.hits ?? 0) > 0 { cacheHits += 1 }
            promptTokens += response.promptTokens
            completionTokens += response.completionTokens
            durationSeconds += max(0.001, response.generationTime)
            ttftSeconds += response.timeToFirstToken
            samples.append(WebAdminBenchmarkSample(
                name: name,
                promptTokens: response.promptTokens,
                completionTokens: response.completionTokens,
                ttftMs: ((response.timeToFirstToken * 1000.0) * 100.0).rounded() / 100.0,
                decodeTPS: ((response.tokensPerSecond * 100.0).rounded()) / 100.0,
                passed: ok
            ))
        }
    }

    private func executeBenchmarkSuite(_ req: WebAdminBenchmarkRequest) async throws(BasaltError) -> WebAdminBenchmarkReport {
        let prompts = Self.bundledPrompts(for: req.suite, contextLength: req.contextLength ?? 4096)
        let iterations = req.iterations ?? 1
        let maxTokens = req.maxTokens ?? 32
        let runId = await state.nextBenchmarkId()
        var acc = BenchmarkAccumulator()

        for iter in 0 ..< iterations {
            for item in prompts {
                var genReq = GenerationRequest(prompt: item.prompt, maxTokens: maxTokens, temperature: 0.0, topP: 1.0)
                    .withOrigin(BenchmarkScoring.origin).withAdapter(req.adapter)
                if item.answer != nil {
                    genReq.isServiceRequest = true
                    genReq.enableThinking = false
                }
                let res = try await orchestrator.generate(request: genReq, modelId: req.model)
                if let answer = item.answer { acc.scores.record(answer, response: res) }
                acc.add(name: "\(item.name)#\(iter + 1)", response: res)
                _ = await state.recordUsage(WebAdminUsageEvent(
                    timestamp: clock().timeIntervalSince1970,
                    promptTokens: res.promptTokens,
                    completionTokens: res.completionTokens,
                    cachedTokens: min(res.promptTokens, res.cacheTelemetry?.cachedTokens ?? 0),
                    durationSeconds: max(0.001, res.generationTime)
                ))
            }
        }
        var report = Self.buildReport(id: runId, suite: req.suite, model: acc.admission?.model ?? "local", acc: acc, now: clock())
        if req.suite == .accuracy {
            report.measurement = try BenchmarkEvidence(
                acc.scores, completionTokens: acc.completionTokens, admission: acc.admission,
                device: hardwareProbe().benchmarkDevice,
                isolated: orchestrator.gate.maxConcurrent == 1
            )
        }
        report.execution = BenchmarkExecution(
            requestedModel: req.model, contextLength: req.contextLength ?? 4096, iterations: iterations,
            admission: acc.admission, measuredCache: acc.measuredCache, measurement: report.measurement
        )
        return report
    }

    private static func buildReport(
        id: String,
        suite: WebAdminBenchmarkSuite,
        model: String,
        acc: BenchmarkAccumulator,
        now: Date
    ) -> WebAdminBenchmarkReport {
        let count = max(1, acc.samples.count)
        let avgTTFT = acc.ttftSeconds / Double(count)
        let prefillTPS = avgTTFT > 0 ? Double(acc.promptTokens) / (avgTTFT * Double(count)) : Double(acc.promptTokens)
        let decodeTPS = acc.durationSeconds > 0 ? Double(acc.completionTokens) / acc.durationSeconds : 0
        let accuracy: Double? = suite == .accuracy ? Double(acc.passedCount) / Double(count) : nil
        return WebAdminBenchmarkReport(
            id: id,
            suite: suite,
            model: model.isEmpty ? "local" : model,
            timestamp: now.timeIntervalSince1970,
            prefillTPS: (prefillTPS * 100.0).rounded() / 100.0,
            decodeTPS: (decodeTPS * 100.0).rounded() / 100.0,
            ttftMs: ((avgTTFT * 1000.0) * 100.0).rounded() / 100.0,
            prefixHitRatio: Double(acc.cacheHits) / Double(count),
            accuracyScore: accuracy,
            samples: acc.samples
        )
    }

    private static func bundledPrompts(for suite: WebAdminBenchmarkSuite, contextLength: Int) -> [(name: String, prompt: String, answer: String?)] {
        switch suite {
        case .throughput:
            return [
                ("pp_tg_cold", "Summarize unified memory bandwidth on Apple Silicon in two sentences.", nil),
                ("pp_tg_prefix", "Summarize unified memory bandwidth on Apple Silicon in two sentences. Include GiB units.", nil),
            ]
        case .longContext:
            let repeatCount = min(64, max(4, contextLength / 256))
            let block = String(repeating: "Basalt KV cache benchmark segment. ", count: repeatCount)
            return [("long_ctx_\(contextLength)", block + "State the key metric name.", nil)]
        case .accuracy:
            return BenchmarkScoring.prompts
        }
    }
}

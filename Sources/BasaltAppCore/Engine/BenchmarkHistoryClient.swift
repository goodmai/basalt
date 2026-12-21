import BasaltCore
import Foundation

public struct HistorySelection: Sendable, Equatable {
    public var baseline: BenchmarkHistory.Run?
    public var candidate: BenchmarkHistory.Run?
    public private(set) var session: String?

    public init() {}

    public var isPair: Bool {
        guard let baseline, let candidate, session != nil else { return false }
        return baseline.id != candidate.id
    }

    public mutating func reconcile(_ history: BenchmarkHistory) {
        if session != history.session || history.session == nil {
            baseline = nil
            candidate = nil
        }
        session = history.session
        if let baseline, !history.runs.contains(baseline) { self.baseline = nil }
        if let candidate, !history.runs.contains(candidate) { self.candidate = nil }
    }

    package func request(_ endpoint: EngineEndpoint) -> URLRequest {
        var request = endpoint.request("admin/api/benchmarks")
        request.timeoutInterval = 15
        request.cachePolicy = .reloadIgnoringLocalCacheData
        if isPair, let url = request.url {
            request.url = url.appending(queryItems: [
                URLQueryItem(name: "session", value: session),
                URLQueryItem(name: "baseline", value: baseline?.id),
                URLQueryItem(name: "candidate", value: candidate?.id),
            ])
        }
        return request
    }

    public func fetch(_ endpoint: EngineEndpoint, using client: URLSession = .engine) async throws -> BenchmarkHistory {
        let (data, response) = try await client.data(for: request(endpoint))
        guard let http = response as? HTTPURLResponse else { throw URLError(.badServerResponse) }
        if [401, 403].contains(http.statusCode) { throw URLError(.userAuthenticationRequired) }
        guard http.statusCode == 200 else { throw URLError(.badServerResponse) }
        return try JSONDecoder().decode(BenchmarkHistory.self, from: data)
    }
}

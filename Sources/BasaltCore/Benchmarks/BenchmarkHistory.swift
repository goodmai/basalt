import Foundation

public struct BenchmarkHistory: Decodable, Equatable, Sendable {
    public struct Run: Decodable, Equatable, Sendable, Identifiable {
        public let id: String
        public let timestamp: Double
        public let suite: String
        public let model: String
        public let execution: BenchmarkExecution?
        public let measurement: BenchmarkEvidence?
    }

    public struct Metric: Codable, Equatable, Sendable {
        public enum Kind: String, Codable, Sendable {
            case prefill, decode, latency, cache, nonempty
        }

        public let kind: Kind
        public let baseline: Double?
        public let candidate: Double?
        public let delta: Double?

        package init(_ kind: Kind, _ first: Double?, _ second: Double?, comparable: Bool) {
            self.kind = kind
            baseline = first
            candidate = second
            if comparable, let first, let second {
                delta = second - first
            } else {
                delta = nil
            }
        }
    }

    public struct Comparison: Codable, Equatable, Sendable {
        public enum Reason: String, Codable, Sendable {
            case identity, workload, invalid
        }
        public let reason: Reason?
        public let metrics: [Metric]
        public let frontier: [BenchmarkFrontier.Point]?

        package init(reason: Reason?, metrics: [Metric], frontier: [BenchmarkFrontier.Point]? = nil) {
            self.reason = reason
            self.metrics = metrics
            self.frontier = frontier
        }
    }

    public let session: String?
    public let runs: [Run]
    public let comparison: Comparison?
}

public struct BenchmarkExecution: Codable, Equatable, Sendable {
    public let requestedModel: String?
    public let runtimeModel: String?
    public let contextLength: Int
    public let iterations: Int
    public let maxTokens: Int?
    public let cachePolicy: String?
    public let measuredCache: Bool
    public let workloadRevision: Int

    enum CodingKeys: String, CodingKey {
        case requestedModel = "requested_model"
        case runtimeModel = "runtime_model"
        case contextLength = "context_length"
        case iterations
        case maxTokens = "max_tokens"
        case cachePolicy = "cache_policy"
        case measuredCache = "measured_cache"
        case workloadRevision = "workload_revision"
    }

    package init(
        requestedModel: String?, contextLength: Int, iterations: Int, admission: BenchmarkAdmission?,
        measuredCache: Bool, measurement: BenchmarkEvidence? = nil
    ) {
        self.requestedModel = requestedModel.flatMap(BenchmarkAdmission.identifier)
        self.contextLength = contextLength
        self.iterations = iterations
        self.measuredCache = measuredCache
        runtimeModel = admission?.model
        maxTokens = admission?.maxTokens
        cachePolicy = measurement == nil ? admission?.cachePolicy : measurement?.cachePolicy
        workloadRevision = measurement == nil ? 1 : 2
    }
}

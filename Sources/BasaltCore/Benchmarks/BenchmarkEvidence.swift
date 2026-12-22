import Foundation

public struct BenchmarkCheckpoint: Codable, Equatable, Sendable {
    public let parent: String
    public let modelRevision: String
    public let variant: String?

    enum CodingKeys: String, CodingKey {
        case parent, variant
        case modelRevision = "model_revision"
    }

    package init?(snapshot: URL) {
        let folder = snapshot.lastPathComponent
        variant = ModelCache.quantFolders.contains(folder) ? folder : nil
        let root = variant == nil ? snapshot : snapshot.deletingLastPathComponent()
        let revision = root.lastPathComponent
        let snapshots = root.deletingLastPathComponent()
        let repository = snapshots.deletingLastPathComponent().lastPathComponent
        let name = ModelCache.canonicalRepoId(from: repository)
        guard snapshots.lastPathComponent == "snapshots",
              repository == "models--" + name.replacingOccurrences(of: "/", with: "--"),
              revision.utf8.count == 40, revision.utf8.allSatisfy({ (48...57).contains($0) || (97...102).contains($0) }),
              BenchmarkAdmission.identifier(name) != nil, SecretRedactor.redact(name) == name else { return nil }
        let components = name.components(separatedBy: "/")
        guard components.count == 2, !components.contains(where: BenchmarkSecretGuard.looksLikeSecret) else { return nil }
        parent = name
        modelRevision = revision
    }
}

package struct BenchmarkProbe: Sendable {
    package let checkpoint: BenchmarkCheckpoint?
    package let adapter: String?
    package let cachePolicy: String
    package let parameters: String
    package var peakBytes: Int

    package init(checkpoint: BenchmarkCheckpoint?, adapter: String?, cachePolicy: String, parameters: String, peakBytes: Int) {
        self.checkpoint = checkpoint
        self.adapter = adapter
        self.cachePolicy = cachePolicy
        self.parameters = parameters
        self.peakBytes = peakBytes
    }
}

package struct BenchmarkScoring: Sendable {
    package static let origin = RequestOrigin(source: "benchmark", endpoint: "/admin/api/benchmarks/run", stream: false)
    package static let prompts: [(name: String, prompt: String, answer: String?)] = [
        ("arith_check", "Compute 17 * 23 and return only the integer.", "391"),
        ("logic_check", "All metals conduct electricity. Copper is a metal. Does copper conduct electricity? Reply only yes or no.", "yes"),
    ]

    fileprivate var correct = 0
    fileprivate var total = 0
    fileprivate var seconds: Double? = 0
    fileprivate var probes: [BenchmarkProbe] = []

    package init() {}

    package mutating func record(_ answer: String, response: GenerationResponse) {
        total += 1
        if response.finishReason == .stop, response.toolCalls?.isEmpty != false,
           response.toolCallRejections == 0, response.toolCallRepairs == 0, response.degenerate == nil,
           response.generatedText.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() == answer {
            correct += 1
        }
        let duration = response.generationTime
        if let prior = seconds, duration > 0, (prior + duration).isFinite {
            seconds = prior + duration
        } else {
            seconds = nil
        }
        if let probe = response.benchmarkProbe, !response.modelModified, response.cachedPromptTokens == 0 {
            probes.append(probe)
        }
    }
}

public struct BenchmarkEvidence: Codable, Equatable, Sendable {
    package static let measuredWindow = "sum-prefill-and-generation/active-mlx-at-entry-and-chunks-v1"

    public let checkpoint: BenchmarkCheckpoint?
    public let adapter: String?
    public let cachePolicy: String?
    public let parameterFingerprint: String?
    public let corpusFingerprint: String
    public let scorerRevision: String
    public let device: String?
    public let timingWindow: String
    public let correct: Int?
    public let total: Int
    public let completionTokens: Int
    public let generationSeconds: Double?
    public let peakBytes: Int?

    enum CodingKeys: String, CodingKey {
        case checkpoint, adapter, device, correct, total
        case cachePolicy = "cache_policy"
        case parameterFingerprint = "parameter_fingerprint"
        case corpusFingerprint = "corpus_fingerprint"
        case scorerRevision = "scorer_revision"
        case timingWindow = "timing_window"
        case completionTokens = "completion_tokens"
        case generationSeconds = "generation_seconds"
        case peakBytes = "peak_bytes"
    }
}

extension BenchmarkEvidence {
    package init(
        _ scores: BenchmarkScoring, completionTokens: Int, admission: BenchmarkAdmission?, device: String?, isolated: Bool
    ) throws(BasaltError) {
        correct = scores.correct
        total = scores.total
        self.completionTokens = completionTokens
        generationSeconds = scores.seconds
        self.device = device
        scorerRevision = "exact-stop-v1"
        timingWindow = Self.measuredWindow
        corpusFingerprint = try CanonicalManifestDigest.sha256Hex(of: BenchmarkScoring.prompts.map {
            [$0.name, $0.prompt, $0.answer]
        })
        let probes = scores.probes
        guard admission != nil, probes.count == total, let first = probes.first,
              probes.allSatisfy({ $0.checkpoint == first.checkpoint && $0.adapter == first.adapter && $0.cachePolicy == first.cachePolicy })
        else {
            checkpoint = nil
            adapter = nil
            cachePolicy = nil
            parameterFingerprint = nil
            peakBytes = nil
            return
        }
        checkpoint = first.checkpoint
        adapter = first.adapter
        cachePolicy = first.cachePolicy
        parameterFingerprint = try CanonicalManifestDigest.sha256Hex(of: probes.map(\.parameters))
        let measured = isolated && probes.allSatisfy { $0.peakBytes > 0 }
        peakBytes = measured ? probes.map(\.peakBytes).max() : nil
    }
}

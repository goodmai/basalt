import Foundation

public enum OpenFrontierDAGProbeError: Error, Sendable, Codable, Equatable, LocalizedError {
    case invalidTargetTokenCount(count: Int, minTokens: Int, maxTokens: Int)
    case invalidDepth(depth: Int, minDepth: Int, maxDepth: Int)
    case invalidBranchingFactor(branchingFactor: Int, minFactor: Int, maxFactor: Int)
    case invalidDistractorRatio(ratio: Double)
    case tokenBudgetTooSmallForGraph(targetTokens: Int, requiredSignalTokens: Int)
    case invalidPenaltyConfiguration(details: String)
    case dagValidationFailed(OpenFrontierDAGError)
    case mismatchedGroundTruth(details: String)
    case digestEncodingFailed(details: String)

    public var errorDescription: String? {
        switch self {
        case .invalidTargetTokenCount(let c, let lo, let hi): "Invalid target token count \(c); expected \(lo)...\(hi)"
        case .invalidDepth(let d, let lo, let hi): "Invalid DAG depth \(d); expected \(lo)...\(hi)"
        case .invalidBranchingFactor(let f, let lo, let hi): "Invalid DAG branching factor \(f); expected \(lo)...\(hi)"
        case .invalidDistractorRatio(let r): "Invalid distractor ratio \(r); expected finite value in 0.0...0.95"
        case .tokenBudgetTooSmallForGraph(let t, let req): "Target token budget \(t) is smaller than required DAG signal tokens \(req)"
        case .invalidPenaltyConfiguration(let msg): "Invalid OpenFrontier DAG penalty configuration: \(msg)"
        case .dagValidationFailed(let err): err.localizedDescription
        case .mismatchedGroundTruth(let msg): "OpenFrontier DAG ground truth mismatch: \(msg)"
        case .digestEncodingFailed(let msg): "OpenFrontier DAG provenance digest encoding failed: \(msg)"
        }
    }
}

public struct OpenFrontierDAGProbeConfig: Sendable, Codable, Equatable {
    public static let schemaVersion = "openfrontier-10k-v1.1.1"
    public static let minimumTargetTokens = 256
    public static let openFrontierMinTokens = OpenFrontierDAGValidator.defaultMinPromptTokens
    public static let openFrontierMaxTokens = OpenFrontierDAGValidator.defaultMaxPromptTokens
    public static let minDepth = 1
    public static let maxDepth = 16
    public static let minBranchingFactor = 1
    public static let maxBranchingFactor = 8
    public static let maxDistractorRatio = 0.95
    public static let resolutionModulus = 999_983

    public let targetTokenCount: Int
    public let depth: Int
    public let branchingFactor: Int
    public let distractorRatio: Double
    public let seed: UInt64

    public var isWithinOpenFrontierSpan: Bool { (Self.openFrontierMinTokens ... Self.openFrontierMaxTokens).contains(targetTokenCount) }

    public init(targetTokenCount: Int = openFrontierMinTokens, depth: Int = 4, branchingFactor: Int = 2, distractorRatio: Double = 0.75, seed: UInt64 = 42) {
        (self.targetTokenCount, self.depth, self.branchingFactor, self.distractorRatio, self.seed) = (targetTokenCount, depth, branchingFactor, distractorRatio, seed)
    }

    public func validate() throws(OpenFrontierDAGProbeError) {
        guard (Self.minimumTargetTokens ... Self.openFrontierMaxTokens).contains(targetTokenCount) else {
            throw .invalidTargetTokenCount(count: targetTokenCount, minTokens: Self.minimumTargetTokens, maxTokens: Self.openFrontierMaxTokens)
        }
        guard (Self.minDepth ... Self.maxDepth).contains(depth) else { throw .invalidDepth(depth: depth, minDepth: Self.minDepth, maxDepth: Self.maxDepth) }
        guard (Self.minBranchingFactor ... Self.maxBranchingFactor).contains(branchingFactor) else {
            throw .invalidBranchingFactor(branchingFactor: branchingFactor, minFactor: Self.minBranchingFactor, maxFactor: Self.maxBranchingFactor)
        }
        guard distractorRatio.isFinite, distractorRatio >= 0.0, distractorRatio <= Self.maxDistractorRatio else {
            throw .invalidDistractorRatio(ratio: distractorRatio)
        }
    }
}

public struct OpenFrontierDAGResolvedNode: Sendable, Codable, Equatable, Identifiable {
    public let id: String
    public let depth: Int
    public let key: String
    public let localOffset: Int
    public let dependencies: [String]
    public let resolvedNumeric: Int
    public let resolvedValue: String
    public var isRoot: Bool { dependencies.isEmpty }

    public init(id: String, depth: Int, key: String, localOffset: Int, dependencies: [String], resolvedNumeric: Int) {
        (self.id, self.depth, self.key, self.localOffset, self.dependencies, self.resolvedNumeric) = (id, depth, key, localOffset, dependencies, resolvedNumeric)
        self.resolvedValue = "OFV-\(depth)-\(id)-\(resolvedNumeric)"
    }

    public func asDAGNode() -> OpenFrontierDAGNode { OpenFrontierDAGNode(id: id, dependencies: dependencies) }
}

public struct OpenFrontierDAGTokenBudget: Sendable, Codable, Equatable {
    public let targetTokenCount: Int
    public let signalTokenCount: Int
    public let distractorTokenCount: Int
    public let neutralTokenCount: Int
    public let decoyRecordCount: Int
    public let nodeCount: Int
    public var totalAllocatedTokens: Int { signalTokenCount + distractorTokenCount + neutralTokenCount }
    public var withinOpenFrontierSpan: Bool { (OpenFrontierDAGProbeConfig.openFrontierMinTokens ... OpenFrontierDAGProbeConfig.openFrontierMaxTokens).contains(targetTokenCount) }

    public init(targetTokenCount: Int, signalTokenCount: Int, distractorTokenCount: Int, neutralTokenCount: Int, decoyRecordCount: Int, nodeCount: Int) {
        (self.targetTokenCount, self.signalTokenCount, self.distractorTokenCount) = (targetTokenCount, signalTokenCount, distractorTokenCount)
        (self.neutralTokenCount, self.decoyRecordCount, self.nodeCount) = (neutralTokenCount, decoyRecordCount, nodeCount)
    }
}

public struct OpenFrontierDAGVerificationKeys: Sendable, Codable, Equatable {
    public let rootKeys: [String: String]
    public let leafKeys: [String: String]
    public let allKeys: [String: String]
    public init(rootKeys: [String: String], leafKeys: [String: String], allKeys: [String: String]) { (self.rootKeys, self.leafKeys, self.allKeys) = (rootKeys, leafKeys, allKeys) }
}

public struct OpenFrontierDAGMetadataReceipt: Sendable, Codable, Equatable {
    public let schemaVersion: String
    public let probeID: String
    public let config: OpenFrontierDAGProbeConfig
    public let budget: OpenFrontierDAGTokenBudget
    public let topologicalOrder: [String]
    public let verificationKeys: OpenFrontierDAGVerificationKeys
    public let provenanceDigestSHA256: String

    public init(probeID: String, config: OpenFrontierDAGProbeConfig, budget: OpenFrontierDAGTokenBudget, topologicalOrder: [String], verificationKeys: OpenFrontierDAGVerificationKeys, provenanceDigestSHA256: String) {
        (self.schemaVersion, self.probeID, self.config) = (OpenFrontierDAGProbeConfig.schemaVersion, probeID, config)
        (self.budget, self.topologicalOrder, self.verificationKeys, self.provenanceDigestSHA256) = (budget, topologicalOrder, verificationKeys, provenanceDigestSHA256)
    }

    public func canonicalJSONData() throws(OpenFrontierDAGProbeError) -> Data {
        do throws(BasaltError) { return try CanonicalManifestDigest.canonicalJSONData(self) }
        catch { throw .digestEncodingFailed(details: error.localizedDescription) }
    }
}

public struct OpenFrontierDAGReference: Sendable, Codable, Equatable {
    public let probeID: String
    public let nodes: [OpenFrontierDAGNode]
    public let groundTruth: [String: String]
    public let depthByNodeID: [String: Int]
    public init(probeID: String, nodes: [OpenFrontierDAGNode], groundTruth: [String: String], depthByNodeID: [String: Int]) {
        (self.probeID, self.nodes, self.groundTruth, self.depthByNodeID) = (probeID, nodes, groundTruth, depthByNodeID)
    }
}

public struct OpenFrontierDAGArtifact: Sendable, Codable, Equatable {
    public let metadata: OpenFrontierDAGMetadataReceipt
    public let nodes: [OpenFrontierDAGResolvedNode]
    public let prompt: String
    public let tokenCount: Int
    public let promptSHA256: String
    public var probeID: String { metadata.probeID }
    public var topologicalOrder: [String] { metadata.topologicalOrder }
    public var rootVerificationKeys: [String: String] { metadata.verificationKeys.rootKeys }
    public var leafVerificationKeys: [String: String] { metadata.verificationKeys.leafKeys }
    public var allVerificationKeys: [String: String] { metadata.verificationKeys.allKeys }
    public var provenanceDigestSHA256: String { metadata.provenanceDigestSHA256 }

    public init(metadata: OpenFrontierDAGMetadataReceipt, nodes: [OpenFrontierDAGResolvedNode], prompt: String, tokenCount: Int, promptSHA256: String) {
        (self.metadata, self.nodes, self.prompt, self.tokenCount, self.promptSHA256) = (metadata, nodes, prompt, tokenCount, promptSHA256)
    }

    public func asValidatorProbe() -> OpenFrontierDAGProbe {
        let solution = leafVerificationKeys.sorted { $0.key < $1.key }.map { "\($0.key)=\($0.value)" }.joined(separator: ";")
        return OpenFrontierDAGProbe(id: metadata.probeID, familyID: "openfrontier-seed-\(metadata.config.seed)", prompt: prompt, solution: solution, promptTokenCount: tokenCount, nodes: nodes.map { $0.asDAGNode() })
    }

    public func asReference() -> OpenFrontierDAGReference {
        var depthMap: [String: Int] = [:]
        for node in nodes { depthMap[node.id] = node.depth }
        return OpenFrontierDAGReference(probeID: metadata.probeID, nodes: nodes.map { $0.asDAGNode() }, groundTruth: allVerificationKeys, depthByNodeID: depthMap)
    }

    public func canonicalJSONData() throws(OpenFrontierDAGProbeError) -> Data {
        do throws(BasaltError) { return try CanonicalManifestDigest.canonicalJSONData(self) }
        catch { throw .digestEncodingFailed(details: error.localizedDescription) }
    }
}

private struct OpenFrontierProvenancePayload: Encodable {
    let schemaVersion: String
    let probeID: String
    let config: OpenFrontierDAGProbeConfig
    let budget: OpenFrontierDAGTokenBudget
    let topologicalOrder: [String]
    let verificationKeys: OpenFrontierDAGVerificationKeys
}

public enum OpenFrontierDAGGenerator {
    public static let headerTokenCount = 10
    public static let statementTokenCount = 8
    public static let footerTokenCount = 7

    public static func estimateBudget(config: OpenFrontierDAGProbeConfig) throws(OpenFrontierDAGProbeError) -> OpenFrontierDAGTokenBudget {
        try config.validate()
        let nodeCount = config.depth * config.branchingFactor + 1
        let signalTokens = headerTokenCount + nodeCount * statementTokenCount + footerTokenCount
        guard signalTokens <= config.targetTokenCount else {
            throw .tokenBudgetTooSmallForGraph(targetTokens: config.targetTokenCount, requiredSignalTokens: signalTokens)
        }
        let filler = config.targetTokenCount - signalTokens
        let decoyCount = max(0, Int((Double(filler) * config.distractorRatio).rounded(.down)) / statementTokenCount)
        let distractorTokens = decoyCount * statementTokenCount
        return OpenFrontierDAGTokenBudget(
            targetTokenCount: config.targetTokenCount, signalTokenCount: signalTokens,
            distractorTokenCount: distractorTokens, neutralTokenCount: filler - distractorTokens,
            decoyRecordCount: decoyCount, nodeCount: nodeCount
        )
    }

    public static func generateMetadata(config: OpenFrontierDAGProbeConfig) throws(OpenFrontierDAGProbeError) -> OpenFrontierDAGMetadataReceipt {
        let budget = try estimateBudget(config: config)
        return try buildMetadata(config: config, budget: budget, nodes: buildNodes(config: config))
    }

    public static func generate(config: OpenFrontierDAGProbeConfig) throws(OpenFrontierDAGProbeError) -> OpenFrontierDAGArtifact {
        let budget = try estimateBudget(config: config)
        let nodes = buildNodes(config: config)
        let metadata = try buildMetadata(config: config, budget: budget, nodes: nodes)
        let prompt = renderPrompt(config: config, budget: budget, nodes: nodes)
        return OpenFrontierDAGArtifact(
            metadata: metadata, nodes: nodes, prompt: prompt,
            tokenCount: countTokens(prompt), promptSHA256: CanonicalManifestDigest.sha256Hex(of: Data(prompt.utf8))
        )
    }

    public static func countTokens(_ text: String) -> Int {
        var count = 0, inToken = false
        for byte in text.utf8 {
            if byte == 0x20 || byte == 0x0A || byte == 0x0D || byte == 0x09 { inToken = false }
            else if !inToken { inToken = true; count += 1 }
        }
        return count
    }

    private static func buildMetadata(config: OpenFrontierDAGProbeConfig, budget: OpenFrontierDAGTokenBudget, nodes: [OpenFrontierDAGResolvedNode]) throws(OpenFrontierDAGProbeError) -> OpenFrontierDAGMetadataReceipt {
        let probeID = "of10k-d\(config.depth)-b\(config.branchingFactor)-t\(config.targetTokenCount)-s\(hex(config.seed, width: 16))"
        let probe = OpenFrontierDAGProbe(id: probeID, familyID: "openfrontier-seed-\(config.seed)", prompt: "metadata", solution: "metadata", promptTokenCount: config.targetTokenCount, nodes: nodes.map { $0.asDAGNode() })
        let order: [String]
        do throws(OpenFrontierDAGError) { order = try OpenFrontierDAGValidator(minPromptTokens: OpenFrontierDAGProbeConfig.minimumTargetTokens, maxPromptTokens: OpenFrontierDAGProbeConfig.openFrontierMaxTokens).topologicalOrder(for: probe) }
        catch { throw .dagValidationFailed(error) }
        let keys = buildVerificationKeys(nodes: nodes)
        let payload = OpenFrontierProvenancePayload(schemaVersion: OpenFrontierDAGProbeConfig.schemaVersion, probeID: probeID, config: config, budget: budget, topologicalOrder: order, verificationKeys: keys)
        let digest: String
        do throws(BasaltError) { digest = try CanonicalManifestDigest.sha256Hex(of: payload) }
        catch { throw .digestEncodingFailed(details: error.localizedDescription) }
        return OpenFrontierDAGMetadataReceipt(probeID: probeID, config: config, budget: budget, topologicalOrder: order, verificationKeys: keys, provenanceDigestSHA256: digest)
    }

    private static func buildVerificationKeys(nodes: [OpenFrontierDAGResolvedNode]) -> OpenFrontierDAGVerificationKeys {
        var dependedUpon = Set<String>()
        for node in nodes { dependedUpon.formUnion(node.dependencies) }
        var rootKeys: [String: String] = [:], leafKeys: [String: String] = [:], allKeys: [String: String] = [:]
        for node in nodes {
            allKeys[node.id] = node.resolvedValue
            if node.dependencies.isEmpty { rootKeys[node.id] = node.resolvedValue }
            if !dependedUpon.contains(node.id) { leafKeys[node.id] = node.resolvedValue }
        }
        return OpenFrontierDAGVerificationKeys(rootKeys: rootKeys, leafKeys: leafKeys, allKeys: allKeys)
    }
}

extension OpenFrontierDAGGenerator {
    private static func buildNodes(config: OpenFrontierDAGProbeConfig) -> [OpenFrontierDAGResolvedNode] {
        var rng = SplitMix64(seed: config.seed)
        let modulus = OpenFrontierDAGProbeConfig.resolutionModulus
        var nodes: [OpenFrontierDAGResolvedNode] = [], previous: [OpenFrontierDAGResolvedNode] = []
        nodes.reserveCapacity(config.depth * config.branchingFactor + 1)
        for layer in 0 ..< config.depth {
            let current = buildLayer(layer: layer, width: config.branchingFactor, previous: previous, modulus: modulus, rng: &rng)
            nodes.append(contentsOf: current)
            previous = current
        }
        nodes.append(buildDerivedNode(id: "of_d\(config.depth)_sink", depth: config.depth, keyPrefix: "K_\(config.depth)_SINK", deps: previous, modulus: modulus, rng: &rng))
        return nodes
    }

    private static func buildLayer(layer: Int, width: Int, previous: [OpenFrontierDAGResolvedNode], modulus: Int, rng: inout SplitMix64) -> [OpenFrontierDAGResolvedNode] {
        var current: [OpenFrontierDAGResolvedNode] = []
        current.reserveCapacity(width)
        for index in 0 ..< width {
            let nodeID = "of_d\(layer)_n\(index)"
            if layer == 0 {
                let key = "K_0_\(index)_\(hex(UInt16(truncatingIfNeeded: rng.next()), width: 4))"
                let baseValue = Int(rng.next() % 900) + 100
                current.append(OpenFrontierDAGResolvedNode(id: nodeID, depth: 0, key: key, localOffset: baseValue, dependencies: [], resolvedNumeric: baseValue))
            } else {
                var picked = [index % previous.count]
                if previous.count > 1 {
                    let extra = (index + 1 + Int(rng.next() % UInt64(previous.count - 1))) % previous.count
                    if !picked.contains(extra) { picked.append(extra) }
                }
                let deps = picked.sorted().map { previous[$0] }
                current.append(buildDerivedNode(id: nodeID, depth: layer, keyPrefix: "K_\(layer)_\(index)", deps: deps, modulus: modulus, rng: &rng))
            }
        }
        return current
    }

    private static func buildDerivedNode(id: String, depth: Int, keyPrefix: String, deps: [OpenFrontierDAGResolvedNode], modulus: Int, rng: inout SplitMix64) -> OpenFrontierDAGResolvedNode {
        let key = "\(keyPrefix)_\(hex(UInt16(truncatingIfNeeded: rng.next()), width: 4))"
        let offset = Int(rng.next() % 97) + 1
        let depSum = deps.reduce(0) { ($0 + $1.resolvedNumeric) % modulus }
        return OpenFrontierDAGResolvedNode(id: id, depth: depth, key: key, localOffset: offset, dependencies: deps.map(\.id), resolvedNumeric: ((depSum + offset) % modulus) + 1)
    }

    private static func hex<T: FixedWidthInteger & UnsignedInteger>(_ value: T, width: Int) -> String {
        let raw = String(value, radix: 16, uppercase: false)
        return raw.count >= width ? raw : String(repeating: "0", count: width - raw.count) + raw
    }

    private static func renderPrompt(config: OpenFrontierDAGProbeConfig, budget: OpenFrontierDAGTokenBudget, nodes: [OpenFrontierDAGResolvedNode]) -> String {
        var shuffleRng = SplitMix64(seed: config.seed &+ 0xD1B5_4A32_D192_ED03)
        var distractorRng = SplitMix64(seed: config.seed &+ 0x94D0_49BB_1331_11EB)
        var shuffled = nodes
        for i in stride(from: shuffled.count - 1, through: 1, by: -1) { shuffled.swapAt(i, Int(shuffleRng.next() % UInt64(i + 1))) }
        var output = String()
        output.reserveCapacity(config.targetTokenCount * 11)
        output.append("OPENFRONTIER_DAG_V1_1_1 SEED \(config.seed) DEPTH \(config.depth) BRANCH \(config.branchingFactor) MOD \(OpenFrontierDAGProbeConfig.resolutionModulus) RULE_SUM_OFFSET")
        let segments = shuffled.count + 1
        var decoyIndex = 0, neutralIndex = 0
        for segment in 0 ..< segments {
            let decoys = budget.decoyRecordCount / segments + (segment < budget.decoyRecordCount % segments ? 1 : 0)
            for _ in 0 ..< decoys {
                let tag = hex(UInt16(truncatingIfNeeded: distractorRng.next()), width: 4)
                output.append("\nDECOY decoy_\(decoyIndex) KEY DK_\(tag) OFFSET \(Int(distractorRng.next() % 97) + 1) DEPS \(decoyIndex > 0 ? "decoy_\(decoyIndex - 1)" : "NONE")")
                decoyIndex += 1
            }
            let neutrals = budget.neutralTokenCount / segments + (segment < budget.neutralTokenCount % segments ? 1 : 0)
            if neutrals > 0 {
                output.append("\n")
                for step in 0 ..< neutrals {
                    if step > 0 { output.append(" ") }
                    output.append("bg_\(Int(distractorRng.next() % 256))_\(neutralIndex)")
                    neutralIndex += 1
                }
            }
            if segment < shuffled.count {
                let node = shuffled[segment]
                let kind = node.dependencies.isEmpty ? "BASE" : "OFFSET"
                let depList = node.dependencies.isEmpty ? "NONE" : node.dependencies.joined(separator: ",")
                output.append("\nDEF \(node.id) KEY \(node.key) \(kind) \(node.localOffset) DEPS \(depList)")
            }
        }
        output.append("\nQUERY RESOLVE ALL VERTICES AND SINK \(nodes.last?.id ?? "of_d\(config.depth)_sink")")
        return output
    }
}

public struct OpenFrontierDAGPenaltyConfig: Sendable, Codable, Equatable {
    public let hallucinationPenaltyPerKey: Double
    public let cycleViolationPenalty: Double
    public let minPassExactMatchRate: Double

    public init(hallucinationPenaltyPerKey: Double = 0.15, cycleViolationPenalty: Double = 0.50, minPassExactMatchRate: Double = 1.0) {
        (self.hallucinationPenaltyPerKey, self.cycleViolationPenalty, self.minPassExactMatchRate) = (hallucinationPenaltyPerKey, cycleViolationPenalty, minPassExactMatchRate)
    }

    public func validate() throws(OpenFrontierDAGProbeError) {
        for (name, value) in [("hallucinationPenaltyPerKey", hallucinationPenaltyPerKey), ("cycleViolationPenalty", cycleViolationPenalty), ("minPassExactMatchRate", minPassExactMatchRate)] where !(value.isFinite && value >= 0.0 && value <= 1.0) {
            throw .invalidPenaltyConfiguration(details: "\(name) must be in 0.0...1.0")
        }
    }
}

public struct OpenFrontierDepthRecall: Sendable, Codable, Equatable {
    public let depth: Int
    public let matchedCount: Int
    public let totalCount: Int
    public let recall: Double
    public init(depth: Int, matchedCount: Int, totalCount: Int, recall: Double) { (self.depth, self.matchedCount, self.totalCount, self.recall) = (depth, matchedCount, totalCount, recall) }
}

public struct OpenFrontierDAGModelOutput: Sendable, Codable, Equatable {
    public let predictedValues: [String: String]
    public let claimedDependencies: [OpenFrontierDAGNode]
    public init(predictedValues: [String: String], claimedDependencies: [OpenFrontierDAGNode] = []) { (self.predictedValues, self.claimedDependencies) = (predictedValues, claimedDependencies) }
}

public struct OpenFrontierDAGScoreSummary: Sendable, Codable, Equatable {
    public let exactMatchCount: Int
    public let totalNodeCount: Int
    public let exactMatchRate: Double
    public let rootExactMatchRate: Double
    public let leafExactMatchRate: Double
    public let sinkExactMatch: Bool
    public init(exactMatchCount: Int, totalNodeCount: Int, exactMatchRate: Double, rootExactMatchRate: Double, leafExactMatchRate: Double, sinkExactMatch: Bool) {
        (self.exactMatchCount, self.totalNodeCount, self.exactMatchRate) = (exactMatchCount, totalNodeCount, exactMatchRate)
        (self.rootExactMatchRate, self.leafExactMatchRate, self.sinkExactMatch) = (rootExactMatchRate, leafExactMatchRate, sinkExactMatch)
    }
}

public struct OpenFrontierDAGPenaltyBreakdown: Sendable, Codable, Equatable {
    public let hallucinatedKeys: [String]
    public let cycleViolationNodeIDs: [String]
    public let hallucinationPenalty: Double
    public let cyclePenalty: Double
    public let totalPenalty: Double
    public let compositeScore: Double
    public var hallucinatedKeyCount: Int { hallucinatedKeys.count }
    public var cycleViolationCount: Int { cycleViolationNodeIDs.count }
    public init(hallucinatedKeys: [String], cycleViolationNodeIDs: [String], hallucinationPenalty: Double, cyclePenalty: Double, totalPenalty: Double, compositeScore: Double) {
        (self.hallucinatedKeys, self.cycleViolationNodeIDs, self.hallucinationPenalty) = (hallucinatedKeys, cycleViolationNodeIDs, hallucinationPenalty)
        (self.cyclePenalty, self.totalPenalty, self.compositeScore) = (cyclePenalty, totalPenalty, compositeScore)
    }
}

public struct OpenFrontierDAGVerificationResult: Sendable, Codable, Equatable {
    public let probeID: String
    public let scores: OpenFrontierDAGScoreSummary
    public let penalties: OpenFrontierDAGPenaltyBreakdown
    public let depthRecall: [OpenFrontierDepthRecall]
    public let passed: Bool
    public var exactMatchRate: Double { scores.exactMatchRate }
    public var sinkExactMatch: Bool { scores.sinkExactMatch }
    public var hallucinatedKeyCount: Int { penalties.hallucinatedKeyCount }
    public var cycleViolationCount: Int { penalties.cycleViolationCount }
    public var compositeScore: Double { penalties.compositeScore }
    public init(probeID: String, scores: OpenFrontierDAGScoreSummary, penalties: OpenFrontierDAGPenaltyBreakdown, depthRecall: [OpenFrontierDepthRecall], passed: Bool) {
        (self.probeID, self.scores, self.penalties, self.depthRecall, self.passed) = (probeID, scores, penalties, depthRecall, passed)
    }
}

public enum OpenFrontierDAGVerifier {
    public static func parseModelOutput(from text: String) -> OpenFrontierDAGModelOutput {
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return OpenFrontierDAGModelOutput(predictedValues: [:]) }
        if trimmed.hasPrefix("{"), let data = trimmed.data(using: .utf8), let decoded = try? JSONDecoder().decode([String: String].self, from: data) {
            return OpenFrontierDAGModelOutput(predictedValues: decoded)
        }
        var predictions: [String: String] = [:], edgeMap: [String: [String]] = [:]
        for rawLine in trimmed.split(whereSeparator: \.isNewline) {
            let line = rawLine.trimmingCharacters(in: .whitespaces)
            guard !line.isEmpty else { continue }
            if parseEdgeLine(line, into: &edgeMap) { continue }
            if let (key, value) = parseAssignmentLine(line) { predictions[key] = value }
        }
        return OpenFrontierDAGModelOutput(predictedValues: predictions, claimedDependencies: edgeMap.keys.sorted().map { OpenFrontierDAGNode(id: $0, dependencies: edgeMap[$0] ?? []) })
    }

    public static func verify(artifact: OpenFrontierDAGArtifact, outputText: String, penaltyConfig: OpenFrontierDAGPenaltyConfig = OpenFrontierDAGPenaltyConfig()) throws(OpenFrontierDAGProbeError) -> OpenFrontierDAGVerificationResult {
        try verify(reference: artifact.asReference(), output: parseModelOutput(from: outputText), penaltyConfig: penaltyConfig)
    }

    public static func verify(artifact: OpenFrontierDAGArtifact, output: OpenFrontierDAGModelOutput, penaltyConfig: OpenFrontierDAGPenaltyConfig = OpenFrontierDAGPenaltyConfig()) throws(OpenFrontierDAGProbeError) -> OpenFrontierDAGVerificationResult {
        try verify(reference: artifact.asReference(), output: output, penaltyConfig: penaltyConfig)
    }

    public static func verify(reference: OpenFrontierDAGReference, output: OpenFrontierDAGModelOutput, penaltyConfig: OpenFrontierDAGPenaltyConfig = OpenFrontierDAGPenaltyConfig()) throws(OpenFrontierDAGProbeError) -> OpenFrontierDAGVerificationResult {
        try penaltyConfig.validate()
        try validateReference(reference)
        let scores = computeScoreSummary(reference: reference, predictions: output.predictedValues)
        let depthRecall = computeDepthRecall(reference: reference, predictions: output.predictedValues)
        let hallucinated = output.predictedValues.keys.filter { reference.groundTruth[$0] == nil }.sorted()
        let cycleNodes = detectClaimedCycleNodes(output.claimedDependencies)
        let hallPenalty = min(1.0, Double(hallucinated.count) * penaltyConfig.hallucinationPenaltyPerKey)
        let cycPenalty = cycleNodes.isEmpty ? 0.0 : penaltyConfig.cycleViolationPenalty
        let totalPenalty = min(1.0, hallPenalty + cycPenalty)
        let penalties = OpenFrontierDAGPenaltyBreakdown(hallucinatedKeys: hallucinated, cycleViolationNodeIDs: cycleNodes, hallucinationPenalty: hallPenalty, cyclePenalty: cycPenalty, totalPenalty: totalPenalty, compositeScore: max(0.0, scores.exactMatchRate - totalPenalty))
        let passed = scores.sinkExactMatch && scores.exactMatchRate >= penaltyConfig.minPassExactMatchRate && hallucinated.isEmpty && cycleNodes.isEmpty
        return OpenFrontierDAGVerificationResult(probeID: reference.probeID, scores: scores, penalties: penalties, depthRecall: depthRecall, passed: passed)
    }

    private static func validateReference(_ reference: OpenFrontierDAGReference) throws(OpenFrontierDAGProbeError) {
        let probe = OpenFrontierDAGProbe(id: reference.probeID, prompt: "reference", solution: "reference", promptTokenCount: 1, nodes: reference.nodes)
        do throws(OpenFrontierDAGError) { _ = try OpenFrontierDAGValidator(minPromptTokens: 1, maxPromptTokens: Int.max).topologicalOrder(for: probe) }
        catch { throw .dagValidationFailed(error) }
        guard reference.groundTruth.count == reference.nodes.count else { throw .mismatchedGroundTruth(details: "groundTruth count must match reference node count") }
        for node in reference.nodes {
            guard let expected = reference.groundTruth[node.id], !expected.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
                throw .mismatchedGroundTruth(details: "missing ground truth for node \(node.id)")
            }
            guard let depth = reference.depthByNodeID[node.id], depth >= 0 else {
                throw .mismatchedGroundTruth(details: "missing non-negative depth for node \(node.id)")
            }
        }
    }
}

extension OpenFrontierDAGVerifier {
    private static func isExactMatch(nodeID: String, reference: OpenFrontierDAGReference, predictions: [String: String]) -> Bool {
        guard let expected = reference.groundTruth[nodeID], let predicted = predictions[nodeID]?.trimmingCharacters(in: .whitespacesAndNewlines) else { return false }
        return predicted == expected
    }

    private static func computeScoreSummary(reference: OpenFrontierDAGReference, predictions: [String: String]) -> OpenFrontierDAGScoreSummary {
        var dependedUpon = Set<String>()
        for node in reference.nodes { dependedUpon.formUnion(node.dependencies) }
        var totalMatched = 0, rootTotal = 0, rootMatched = 0, leafTotal = 0, leafMatched = 0
        for node in reference.nodes {
            let matched = isExactMatch(nodeID: node.id, reference: reference, predictions: predictions)
            if matched { totalMatched += 1 }
            if node.dependencies.isEmpty { rootTotal += 1; if matched { rootMatched += 1 } }
            if !dependedUpon.contains(node.id) { leafTotal += 1; if matched { leafMatched += 1 } }
        }
        let total = reference.nodes.count
        return OpenFrontierDAGScoreSummary(
            exactMatchCount: totalMatched, totalNodeCount: total, exactMatchRate: total > 0 ? Double(totalMatched) / Double(total) : 0.0,
            rootExactMatchRate: rootTotal > 0 ? Double(rootMatched) / Double(rootTotal) : 0.0,
            leafExactMatchRate: leafTotal > 0 ? Double(leafMatched) / Double(leafTotal) : 0.0, sinkExactMatch: leafTotal > 0 && leafMatched == leafTotal
        )
    }

    private static func computeDepthRecall(reference: OpenFrontierDAGReference, predictions: [String: String]) -> [OpenFrontierDepthRecall] {
        var buckets: [Int: (matched: Int, total: Int)] = [:]
        for node in reference.nodes {
            let depth = reference.depthByNodeID[node.id] ?? 0
            var entry = buckets[depth] ?? (0, 0)
            entry.total += 1
            if isExactMatch(nodeID: node.id, reference: reference, predictions: predictions) { entry.matched += 1 }
            buckets[depth] = entry
        }
        return buckets.keys.sorted().map { depth in
            let entry = buckets[depth] ?? (0, 0)
            return OpenFrontierDepthRecall(depth: depth, matchedCount: entry.matched, totalCount: entry.total, recall: entry.total > 0 ? Double(entry.matched) / Double(entry.total) : 0.0)
        }
    }

    private static func detectClaimedCycleNodes(_ claimed: [OpenFrontierDAGNode]) -> [String] {
        guard !claimed.isEmpty else { return [] }
        var merged: [String: Set<String>] = [:]
        for node in claimed {
            let trimmedID = node.id.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !trimmedID.isEmpty else { continue }
            var deps = merged[trimmedID] ?? Set<String>()
            for rawDep in node.dependencies {
                let depID = rawDep.trimmingCharacters(in: .whitespacesAndNewlines)
                guard !depID.isEmpty else { continue }
                deps.insert(depID)
                if merged[depID] == nil { merged[depID] = Set<String>() }
            }
            merged[trimmedID] = deps
        }
        guard !merged.isEmpty else { return [] }
        let nodes = merged.keys.sorted().map { OpenFrontierDAGNode(id: $0, dependencies: (merged[$0] ?? []).sorted()) }
        let probe = OpenFrontierDAGProbe(id: "claimed-trace", prompt: "claimed", solution: "claimed", promptTokenCount: 1, nodes: nodes)
        do throws(OpenFrontierDAGError) { _ = try OpenFrontierDAGValidator(minPromptTokens: 1, maxPromptTokens: Int.max).topologicalOrder(for: probe); return [] }
        catch { if case .cycleDetected(_, let cycleIDs) = error { return cycleIDs }; return [] }
    }

    private static func parseEdgeLine(_ line: String, into edgeMap: inout [String: [String]]) -> Bool {
        guard line.hasPrefix("EDGE ") || line.hasPrefix("DEP ") else { return false }
        let body = String(line.dropFirst(line.hasPrefix("EDGE ") ? 5 : 4))
        let separator = body.contains("->") ? "->" : (body.contains("<-") ? "<-" : "")
        guard !separator.isEmpty, let range = body.range(of: separator) else { return true }
        let lhs = body[..<range.lowerBound].trimmingCharacters(in: .whitespaces)
        let rhs = body[range.upperBound...].trimmingCharacters(in: .whitespaces)
        guard !lhs.isEmpty, !rhs.isEmpty else { return true }
        edgeMap[lhs, default: []].append(contentsOf: rhs.split(separator: ",").map { $0.trimmingCharacters(in: .whitespaces) }.filter { !$0.isEmpty })
        return true
    }

    private static func parseAssignmentLine(_ line: String) -> (String, String)? {
        guard let idx = line.firstIndex(where: { $0 == "=" || $0 == ":" }) else { return nil }
        let key = line[..<idx].trimmingCharacters(in: .whitespaces)
        let value = line[line.index(after: idx)...].trimmingCharacters(in: .whitespaces)
        guard !key.isEmpty, !value.isEmpty, !key.contains(" ") else { return nil }
        return (key, value)
    }
}

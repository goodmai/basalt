import Foundation

public enum KnowledgeMemoryError: Error, Sendable, Equatable, LocalizedError {
    case invalidConfiguration(String)
    case invalidInput(String)
    case nonFiniteValue(String)
    case duplicateNodeID(String)
    case danglingParent(nodeID: String, parentID: String)
    case cycleDetected(String)
    case nodeLimitExceeded(limit: Int)
    case depthLimitExceeded(nodeID: String, limit: Int)
    case invalidDecayParameters(String)
    case dimensionMismatch(expected: Int, actual: Int)

    public var errorDescription: String? {
        switch self {
        case .invalidConfiguration(let detail): "Invalid knowledge memory configuration: \(detail)"
        case .invalidInput(let detail): "Invalid knowledge memory input: \(detail)"
        case .nonFiniteValue(let field): "Non-finite value in '\(field)'"
        case .duplicateNodeID(let id): "Duplicate node identifier '\(id)'"
        case .danglingParent(let nodeID, let parentID): "Node '\(nodeID)' references missing parent '\(parentID)'"
        case .cycleDetected(let id): "Cycle detected involving node '\(id)'"
        case .nodeLimitExceeded(let limit): "Graph node count exceeds maximum limit \(limit)"
        case .depthLimitExceeded(let nodeID, let limit): "Node '\(nodeID)' exceeds maximum DAG depth \(limit)"
        case .invalidDecayParameters(let detail): "Invalid decay parameters: \(detail)"
        case .dimensionMismatch(let expected, let actual): "Embedding dimension mismatch: expected \(expected), got \(actual)"
        }
    }
}

package enum FrontierVectorMath {
    package static func isValidIdentifier(_ value: String) -> Bool {
        guard !value.isEmpty, !value.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else { return false }
        for scalar in value.unicodeScalars {
            if scalar.value < 0x20 || (scalar.value >= 0x7F && scalar.value <= 0x9F) || scalar.value == 0x00AD || scalar.value == 0xFEFF {
                return false
            }
            switch scalar.properties.generalCategory {
            case .control, .format, .surrogate, .privateUse, .unassigned:
                return false
            default:
                continue
            }
        }
        return true
    }

    package static func safeCosine(_ lhs: [Double], _ rhs: [Double]) -> (similarity: Double, nonZeroPair: Bool)? {
        guard !lhs.isEmpty, lhs.count == rhs.count else { return nil }
        var maxL = 0.0
        var maxR = 0.0
        for idx in lhs.indices {
            let a = lhs[idx]
            let b = rhs[idx]
            guard a.isFinite, b.isFinite else { return nil }
            maxL = max(maxL, abs(a))
            maxR = max(maxR, abs(b))
        }
        if maxL == 0.0 || maxR == 0.0 { return (0.0, false) }
        var dot = 0.0
        var normSqL = 0.0
        var normSqR = 0.0
        for idx in lhs.indices {
            let a = lhs[idx] / maxL
            let b = rhs[idx] / maxR
            dot += a * b
            normSqL += a * a
            normSqR += b * b
        }
        let denom = Foundation.sqrt(normSqL) * Foundation.sqrt(normSqR)
        guard denom.isFinite, denom > 0.0 else { return (0.0, false) }
        let value = max(-1.0, min(1.0, dot / denom))
        return value.isFinite ? (value, true) : nil
    }
}

public struct ThreadAtlasConfig: Sendable, Codable, Equatable {
    public var minDirectQuerySim: Double
    public var decayHalfLifeHours: Double
    public var maxNodes: Int
    public var maxDepth: Int
    public var topK: Int
    public var ancestryDecay: Double

    public init(
        minDirectQuerySim: Double = 0.55,
        decayHalfLifeHours: Double = 168.0,
        maxNodes: Int = 4096,
        maxDepth: Int = 64,
        topK: Int = 8,
        ancestryDecay: Double = 0.25
    ) {
        self.minDirectQuerySim = minDirectQuerySim
        self.decayHalfLifeHours = decayHalfLifeHours
        self.maxNodes = maxNodes
        self.maxDepth = maxDepth
        self.topK = topK
        self.ancestryDecay = ancestryDecay
    }

    @discardableResult
    public func validated() throws(KnowledgeMemoryError) -> Self {
        guard minDirectQuerySim.isFinite, minDirectQuerySim >= -1.0, minDirectQuerySim <= 1.0 else {
            throw .invalidConfiguration("minDirectQuerySim must be finite in [-1, 1]")
        }
        guard decayHalfLifeHours.isFinite, decayHalfLifeHours > 0.0 else {
            throw .invalidDecayParameters("decayHalfLifeHours must be finite and > 0")
        }
        guard maxNodes > 0, maxDepth >= 0, topK > 0 else {
            throw .invalidConfiguration("maxNodes and topK must be > 0 and maxDepth >= 0")
        }
        guard ancestryDecay.isFinite, ancestryDecay >= 0.0, ancestryDecay <= 1.0 else {
            throw .invalidConfiguration("ancestryDecay must be finite in [0, 1]")
        }
        return self
    }
}

public struct ThreadAtlasNode: Sendable, Codable, Equatable {
    public let chunk: RAGDocumentChunk
    public let sourceDocID: String
    public let parentIDs: [String]
    public let ageHours: Double
    public let confidence: Double
    public let directQuerySim: Double?

    public init(
        chunk: RAGDocumentChunk,
        sourceDocID: String,
        parentIDs: [String] = [],
        ageHours: Double = 0.0,
        confidence: Double = 1.0,
        directQuerySim: Double? = nil
    ) {
        self.chunk = chunk
        self.sourceDocID = sourceDocID
        self.parentIDs = parentIDs
        self.ageHours = ageHours
        self.confidence = confidence
        self.directQuerySim = directQuerySim
    }

    public func withDirectQuerySim(_ similarity: Double?) -> ThreadAtlasNode {
        ThreadAtlasNode(chunk: chunk, sourceDocID: sourceDocID, parentIDs: parentIDs, ageHours: ageHours, confidence: confidence, directQuerySim: similarity)
    }
}

public struct ThreadAtlasHit: Sendable, Codable, Equatable {
    public let chunk: RAGDocumentChunk
    public let sourceDocID: String
    public let directQuerySim: Double
    public let decayedWeight: Double
    public let auditScore: Double
    public let lineageIDs: [String]
}

public enum ThreadAtlasGraphCore: Sendable {
    public static func decayedWeight(
        confidence: Double,
        ageHours: Double,
        halfLifeHours: Double
    ) throws(KnowledgeMemoryError) -> Double {
        guard halfLifeHours.isFinite, halfLifeHours > 0.0 else {
            throw .invalidDecayParameters("halfLifeHours must be finite and > 0")
        }
        guard ageHours.isFinite, ageHours >= 0.0 else {
            throw .invalidDecayParameters("ageHours must be finite and >= 0")
        }
        guard confidence.isFinite, confidence >= 0.0, confidence <= 1.0 else {
            throw .invalidDecayParameters("confidence must be finite in [0, 1]")
        }
        let factor = Foundation.pow(2.0, -ageHours / halfLifeHours)
        guard factor.isFinite, factor >= 0.0 else { throw .nonFiniteValue("decayFactor") }
        return confidence * factor
    }

    public static func validateDAG(
        _ nodes: [ThreadAtlasNode],
        config: ThreadAtlasConfig = .init()
    ) throws(KnowledgeMemoryError) -> [String: ThreadAtlasNode] {
        try config.validated()
        guard nodes.count <= config.maxNodes else { throw .nodeLimitExceeded(limit: config.maxNodes) }
        let nodeMap = try indexAndValidateNodes(nodes, halfLifeHours: config.decayHalfLifeHours)
        try validateParentEdges(in: nodeMap)
        try verifyAcyclicAndDepth(in: nodeMap, maxDepth: config.maxDepth)
        return nodeMap
    }

    public static func deduplicatedLineage(of nodeID: String, in nodeMap: [String: ThreadAtlasNode]) -> [String] {
        guard let root = nodeMap[nodeID] else { return [] }
        var visited: Set<String> = []
        var stack = root.parentIDs
        while let current = stack.popLast() {
            if current == nodeID || !visited.insert(current).inserted { continue }
            if let parentNode = nodeMap[current] {
                stack.append(contentsOf: parentNode.parentIDs)
            }
        }
        return visited.sorted()
    }

    public static func retrieveAudited(
        nodes: [ThreadAtlasNode],
        config: ThreadAtlasConfig = .init()
    ) throws(KnowledgeMemoryError) -> [ThreadAtlasHit] {
        let nodeMap = try validateDAG(nodes, config: config)
        let sortedIDs = nodeMap.keys.sorted()
        var weights: [String: Double] = [:]
        weights.reserveCapacity(nodeMap.count)
        for id in sortedIDs {
            guard let node = nodeMap[id] else { continue }
            weights[id] = try decayedWeight(confidence: node.confidence, ageHours: node.ageHours, halfLifeHours: config.decayHalfLifeHours)
        }
        var hits: [ThreadAtlasHit] = []
        for id in sortedIDs {
            guard let node = nodeMap[id],
                  let sim = node.directQuerySim,
                  sim.isFinite,
                  sim >= config.minDirectQuerySim,
                  let weight = weights[id]
            else { continue }
            let lineage = deduplicatedLineage(of: id, in: nodeMap)
            var ancestorSum = 0.0
            for ancestorID in lineage { ancestorSum += weights[ancestorID] ?? 0.0 }
            let ancestorBoost = lineage.isEmpty ? 0.0 : ancestorSum / Double(lineage.count)
            let auditScore = sim * weight * (1.0 + config.ancestryDecay * ancestorBoost)
            guard auditScore.isFinite else { throw .nonFiniteValue("auditScore") }
            hits.append(ThreadAtlasHit(chunk: node.chunk, sourceDocID: node.sourceDocID, directQuerySim: sim, decayedWeight: weight, auditScore: auditScore, lineageIDs: lineage))
        }
        hits.sort { $0.auditScore != $1.auditScore ? $0.auditScore > $1.auditScore : $0.chunk.id < $1.chunk.id }
        return Array(hits.prefix(config.topK))
    }
}

private extension ThreadAtlasGraphCore {
    static func indexAndValidateNodes(_ nodes: [ThreadAtlasNode], halfLifeHours: Double) throws(KnowledgeMemoryError) -> [String: ThreadAtlasNode] {
        var nodeMap: [String: ThreadAtlasNode] = [:]
        nodeMap.reserveCapacity(nodes.count)
        for node in nodes {
            guard FrontierVectorMath.isValidIdentifier(node.chunk.id) else {
                throw .invalidInput("chunk.id must be non-blank without control characters")
            }
            guard FrontierVectorMath.isValidIdentifier(node.sourceDocID) else {
                throw .invalidInput("sourceDocID must be non-blank without control characters")
            }
            guard nodeMap[node.chunk.id] == nil else { throw .duplicateNodeID(node.chunk.id) }
            _ = try decayedWeight(confidence: node.confidence, ageHours: node.ageHours, halfLifeHours: halfLifeHours)
            nodeMap[node.chunk.id] = node
        }
        return nodeMap
    }

    static func validateParentEdges(in nodeMap: [String: ThreadAtlasNode]) throws(KnowledgeMemoryError) {
        for id in nodeMap.keys.sorted() {
            guard let node = nodeMap[id] else { continue }
            for parentID in node.parentIDs {
                if parentID == id { throw .cycleDetected(id) }
                guard nodeMap[parentID] != nil else { throw .danglingParent(nodeID: id, parentID: parentID) }
            }
        }
    }

    static func verifyAcyclicAndDepth(in nodeMap: [String: ThreadAtlasNode], maxDepth: Int) throws(KnowledgeMemoryError) {
        var color: [String: UInt8] = [:]
        var depth: [String: Int] = [:]
        color.reserveCapacity(nodeMap.count)
        depth.reserveCapacity(nodeMap.count)
        for startID in nodeMap.keys.sorted() where color[startID] == nil {
            try visitComponent(startID: startID, nodeMap: nodeMap, maxDepth: maxDepth, color: &color, depth: &depth)
        }
    }

    static func visitComponent(
        startID: String,
        nodeMap: [String: ThreadAtlasNode],
        maxDepth: Int,
        color: inout [String: UInt8],
        depth: inout [String: Int]
    ) throws(KnowledgeMemoryError) {
        var stack: [(id: String, nextIndex: Int)] = [(startID, 0)]
        color[startID] = 1
        while !stack.isEmpty {
            let idx = stack.count - 1
            let currentID = stack[idx].id
            let nextIndex = stack[idx].nextIndex
            guard let node = nodeMap[currentID] else { stack.removeLast(); continue }
            if nextIndex < node.parentIDs.count {
                stack[idx].nextIndex = nextIndex + 1
                let parentID = node.parentIDs[nextIndex]
                let state = color[parentID] ?? 0
                if state == 1 { throw .cycleDetected(parentID) }
                if state == 0 {
                    color[parentID] = 1
                    stack.append((parentID, 0))
                }
                continue
            }
            var nodeDepth = 0
            for parentID in node.parentIDs {
                nodeDepth = max(nodeDepth, (depth[parentID] ?? 0) + 1)
            }
            guard nodeDepth <= maxDepth else { throw .depthLimitExceeded(nodeID: currentID, limit: maxDepth) }
            depth[currentID] = nodeDepth
            color[currentID] = 2
            stack.removeLast()
        }
    }
}

public struct IMPRINTSessionRecord: Sendable, Codable, Equatable {
    public let id: String
    public let summaryText: String
    public let ageHours: Double
    public let salience: Double
    public let cosineSimilarity: Double?

    public init(id: String, summaryText: String, ageHours: Double = 0.0, salience: Double = 1.0, cosineSimilarity: Double? = nil) {
        self.id = id
        self.summaryText = summaryText
        self.ageHours = ageHours
        self.salience = salience
        self.cosineSimilarity = cosineSimilarity
    }

    public func withCosineSimilarity(_ cosine: Double?) -> IMPRINTSessionRecord {
        IMPRINTSessionRecord(id: id, summaryText: summaryText, ageHours: ageHours, salience: salience, cosineSimilarity: cosine)
    }
}

public struct IMPRINTConfig: Sendable, Codable, Equatable {
    public var halfLifeHours: Double
    public var lexicalWeight: Double
    public var cosineWeight: Double
    public var minScore: Double
    public var topK: Int

    public init(halfLifeHours: Double = 72.0, lexicalWeight: Double = 0.4, cosineWeight: Double = 0.6, minScore: Double = 0.0, topK: Int = 5) {
        self.halfLifeHours = halfLifeHours
        self.lexicalWeight = lexicalWeight
        self.cosineWeight = cosineWeight
        self.minScore = minScore
        self.topK = topK
    }

    @discardableResult
    public func validated() throws(KnowledgeMemoryError) -> Self {
        guard halfLifeHours.isFinite, halfLifeHours > 0.0 else {
            throw .invalidDecayParameters("halfLifeHours must be finite and > 0")
        }
        let weightSum = lexicalWeight + cosineWeight
        guard lexicalWeight.isFinite, lexicalWeight >= 0.0, cosineWeight.isFinite, cosineWeight >= 0.0, weightSum.isFinite, weightSum > 0.0 else {
            throw .invalidConfiguration("lexicalWeight and cosineWeight must be finite, >= 0, with finite positive sum")
        }
        guard minScore.isFinite, topK > 0 else {
            throw .invalidConfiguration("minScore must be finite and topK > 0")
        }
        return self
    }
}

public struct IMPRINTHit: Sendable, Codable, Equatable {
    public let id: String
    public let lexicalScore: Double
    public let cosineScore: Double
    public let decayedWeight: Double
    public let score: Double
}

public enum IMPRINTMemoryCore: Sendable {
    public static func retrieve(
        query: String,
        records: [IMPRINTSessionRecord],
        config: IMPRINTConfig = .init()
    ) throws(KnowledgeMemoryError) -> [IMPRINTHit] {
        try config.validated()
        let queryTerms = ContrastiveRAGCore.normalizedTerms(in: query)
        var seen: Set<String> = []
        seen.reserveCapacity(records.count)
        var hits: [IMPRINTHit] = []
        for record in records {
            guard FrontierVectorMath.isValidIdentifier(record.id) else {
                throw .invalidInput("IMPRINT record id must be non-blank without control characters")
            }
            guard seen.insert(record.id).inserted else { throw .duplicateNodeID(record.id) }
            let decayed = try ThreadAtlasGraphCore.decayedWeight(confidence: record.salience, ageHours: record.ageHours, halfLifeHours: config.halfLifeHours)
            let lexical = Double(ContrastiveRAGCore.lexicalOverlapScore(queryTerms: queryTerms, text: record.summaryText))
            let cosineScore: Double
            let combined: Double
            if let cosine = record.cosineSimilarity {
                guard cosine.isFinite else { throw .nonFiniteValue("cosineSimilarity") }
                guard cosine >= -1.0 - 1e-6, cosine <= 1.0 + 1e-6 else {
                    throw .invalidInput("cosineSimilarity must be within [-1, 1]")
                }
                cosineScore = min(1.0, max(-1.0, cosine))
                combined = (config.lexicalWeight * lexical + config.cosineWeight * cosineScore) / (config.lexicalWeight + config.cosineWeight)
            } else {
                cosineScore = 0.0
                combined = config.lexicalWeight > 0.0 ? lexical : 0.0
            }
            let score = combined * decayed
            guard score.isFinite else { throw .nonFiniteValue("imprintScore") }
            guard score >= config.minScore else { continue }
            hits.append(IMPRINTHit(id: record.id, lexicalScore: lexical, cosineScore: cosineScore, decayedWeight: decayed, score: score))
        }
        hits.sort { $0.score != $1.score ? $0.score > $1.score : $0.id < $1.id }
        return Array(hits.prefix(config.topK))
    }
}

public struct SPARConfig: Sendable, Codable, Equatable {
    public var entropyThreshold: Double
    public var cooldownSeconds: Double
    public var maxQueriesPerTurn: Int

    public init(entropyThreshold: Double = 0.7, cooldownSeconds: Double = 5.0, maxQueriesPerTurn: Int = 2) {
        self.entropyThreshold = entropyThreshold
        self.cooldownSeconds = cooldownSeconds
        self.maxQueriesPerTurn = maxQueriesPerTurn
    }

    var isValid: Bool {
        entropyThreshold.isFinite && entropyThreshold >= 0.0 && cooldownSeconds.isFinite && cooldownSeconds >= 0.0 && maxQueriesPerTurn >= 0
    }
}

public struct SPARState: Sendable, Codable, Equatable {
    public var turnQueriesIssued: Int
    public var queryInFlight: Bool
    public var secondsSinceLastQuery: Double

    public init(turnQueriesIssued: Int = 0, queryInFlight: Bool = false, secondsSinceLastQuery: Double = 0.0) {
        self.turnQueriesIssued = turnQueriesIssued
        self.queryInFlight = queryInFlight
        self.secondsSinceLastQuery = secondsSinceLastQuery
    }
}

public enum SPARAction: Sendable, Codable, Equatable {
    case wait(reason: String)
    case suppressed(reason: String)
    case triggerQuery
}

public enum SPARProactiveCore: Sendable {
    public static func decide(entropy: Double, state: SPARState, config: SPARConfig = .init()) -> (action: SPARAction, nextState: SPARState) {
        guard config.isValid else { return (.suppressed(reason: "invalid_config"), state) }
        guard entropy.isFinite, entropy >= 0.0 else { return (.suppressed(reason: "invalid_entropy"), state) }
        guard state.secondsSinceLastQuery.isFinite, state.secondsSinceLastQuery >= 0.0 else { return (.suppressed(reason: "invalid_elapsed_time"), state) }
        if state.queryInFlight { return (.wait(reason: "query_in_flight"), state) }
        guard state.turnQueriesIssued >= 0 else { return (.suppressed(reason: "invalid_turn_count"), state) }
        if state.turnQueriesIssued >= config.maxQueriesPerTurn { return (.suppressed(reason: "turn_cap_reached"), state) }
        if state.secondsSinceLastQuery < config.cooldownSeconds { return (.wait(reason: "cooldown_active"), state) }
        if entropy < config.entropyThreshold { return (.wait(reason: "entropy_below_threshold"), state) }
        return (.triggerQuery, SPARState(turnQueriesIssued: state.turnQueriesIssued + 1, queryInFlight: true, secondsSinceLastQuery: 0.0))
    }
}

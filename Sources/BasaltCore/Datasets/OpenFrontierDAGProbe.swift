import Foundation

public enum OpenFrontierDAGError: Error, Sendable, Codable, Equatable, LocalizedError {
    case invalidTokenWindow(minTokens: Int, maxTokens: Int)
    case emptyProbeID
    case duplicateProbeID(probeID: String)
    case emptyPrompt(probeID: String)
    case emptySolution(probeID: String)
    case emptyGraph(probeID: String)
    case emptyNodeID(probeID: String)
    case duplicateNodeID(probeID: String, nodeID: String)
    case missingDependency(probeID: String, nodeID: String, dependencyID: String)
    case cycleDetected(probeID: String, cycleNodeIDs: [String])
    case promptTokenCountOutOfBounds(probeID: String, tokenCount: Int, minTokens: Int, maxTokens: Int)

    public var errorDescription: String? {
        switch self {
        case .invalidTokenWindow(let minT, let maxT): "Invalid OpenFrontier token window: min \(minT) must be positive and <= max \(maxT)"
        case .emptyProbeID: "OpenFrontier DAG probe id cannot be empty"
        case .duplicateProbeID(let probeID): "Duplicate OpenFrontier DAG probe id: \(probeID)"
        case .emptyPrompt(let probeID): "OpenFrontier DAG probe \(probeID) prompt cannot be empty"
        case .emptySolution(let probeID): "OpenFrontier DAG probe \(probeID) solution cannot be empty"
        case .emptyGraph(let probeID): "OpenFrontier DAG probe \(probeID) graph must contain at least one node"
        case .emptyNodeID(let probeID): "OpenFrontier DAG probe \(probeID) contains an empty node id"
        case .duplicateNodeID(let probeID, let nodeID): "OpenFrontier DAG probe \(probeID) contains duplicate node id: \(nodeID)"
        case .missingDependency(let probeID, let nodeID, let dep): "OpenFrontier DAG probe \(probeID) node \(nodeID) references missing dependency: \(dep)"
        case .cycleDetected(let probeID, let ids): "OpenFrontier DAG probe \(probeID) contains a cycle involving nodes: \(ids.joined(separator: ", "))"
        case .promptTokenCountOutOfBounds(let probeID, let count, let minT, let maxT): "OpenFrontier DAG probe \(probeID) token count \(count) outside [\(minT), \(maxT)]"
        }
    }
}

public struct OpenFrontierDAGNode: Sendable, Codable, Equatable, Identifiable {
    public let id: String
    public let dependencies: [String]

    public init(id: String, dependencies: [String] = []) {
        (self.id, self.dependencies) = (id, dependencies)
    }
}

public struct OpenFrontierDAGProbe: Sendable, Codable, Equatable, Identifiable {
    public let id: String
    public let familyID: String?
    public let prompt: String
    public let solution: String
    public let promptTokenCount: Int
    public let nodes: [OpenFrontierDAGNode]

    public init(
        id: String, familyID: String? = nil, prompt: String,
        solution: String, promptTokenCount: Int, nodes: [OpenFrontierDAGNode]
    ) {
        (self.id, self.familyID, self.prompt) = (id, familyID, prompt)
        (self.solution, self.promptTokenCount, self.nodes) = (solution, promptTokenCount, nodes)
    }
}

public struct OpenFrontierValidatedProbe: Sendable, Codable, Equatable {
    public let probeID: String
    public let familyID: String?
    public let promptTokenCount: Int
    public let topologicalOrder: [String]
    public let promptFingerprint: String
    public let solutionFingerprint: String

    public init(
        probeID: String, familyID: String?, promptTokenCount: Int,
        topologicalOrder: [String], promptFingerprint: String, solutionFingerprint: String
    ) {
        (self.probeID, self.familyID, self.promptTokenCount) = (probeID, familyID, promptTokenCount)
        (self.topologicalOrder, self.promptFingerprint, self.solutionFingerprint) = (
            topologicalOrder, promptFingerprint, solutionFingerprint
        )
    }
}

public struct OpenFrontierConnectedComponent: Sendable, Codable, Equatable {
    public let componentID: String
    public let probeIDs: [String]
    public let familyIDs: [String]

    public init(componentID: String, probeIDs: [String], familyIDs: [String]) {
        (self.componentID, self.probeIDs, self.familyIDs) = (componentID, probeIDs, familyIDs)
    }
}

public enum OpenFrontierQuarantineReason: String, Sendable, Codable, Equatable, CaseIterable {
    case probeIDOverlap = "probe_id_overlap"
    case promptFingerprintOverlap = "prompt_fingerprint_overlap"
    case solutionFingerprintOverlap = "solution_fingerprint_overlap"
    case familyOverlap = "family_overlap"
    case componentTransitiveOverlap = "component_transitive_overlap"
}

public struct OpenFrontierQuarantinedProbe: Sendable, Codable, Equatable {
    public let probeID: String
    public let componentID: String
    public let reasons: [OpenFrontierQuarantineReason]
    public let matchedTrainingProbeIDs: [String]

    public init(
        probeID: String, componentID: String,
        reasons: [OpenFrontierQuarantineReason], matchedTrainingProbeIDs: [String]
    ) {
        (self.probeID, self.componentID) = (probeID, componentID)
        (self.reasons, self.matchedTrainingProbeIDs) = (reasons, matchedTrainingProbeIDs)
    }
}

public struct OpenFrontierQuarantineReport: Sendable, Codable, Equatable {
    public let cleanProbes: [OpenFrontierDAGProbe]
    public let quarantinedProbes: [OpenFrontierQuarantinedProbe]
    public let components: [OpenFrontierConnectedComponent]
    public let totalEvaluationCount: Int
    public let totalTrainingCount: Int

    public var hasContamination: Bool { !quarantinedProbes.isEmpty }
    public var cleanProbeIDs: [String] { cleanProbes.map(\.id) }
    public var quarantinedProbeIDs: [String] { quarantinedProbes.map(\.probeID) }

    public init(
        cleanProbes: [OpenFrontierDAGProbe], quarantinedProbes: [OpenFrontierQuarantinedProbe],
        components: [OpenFrontierConnectedComponent], totalEvaluationCount: Int, totalTrainingCount: Int
    ) {
        (self.cleanProbes, self.quarantinedProbes, self.components) = (cleanProbes, quarantinedProbes, components)
        (self.totalEvaluationCount, self.totalTrainingCount) = (totalEvaluationCount, totalTrainingCount)
    }
}

public struct OpenFrontierDAGValidator: Sendable, Codable, Equatable {
    public static let pinnedDatasetRevision = "9464ec5b173d51d2e70ed96beaaa9b1373d043de"
    public static let defaultMinPromptTokens = 46_774
    public static let defaultMaxPromptTokens = 68_186
    public static let defaultTokenWindow: ClosedRange<Int> = defaultMinPromptTokens ... defaultMaxPromptTokens

    public let minPromptTokens: Int
    public let maxPromptTokens: Int

    public var tokenWindow: ClosedRange<Int>? {
        guard minPromptTokens > 0, minPromptTokens <= maxPromptTokens else { return nil }
        return minPromptTokens ... maxPromptTokens
    }

    public init(minPromptTokens: Int = defaultMinPromptTokens, maxPromptTokens: Int = defaultMaxPromptTokens) {
        (self.minPromptTokens, self.maxPromptTokens) = (minPromptTokens, maxPromptTokens)
    }

    public init(tokenWindow: ClosedRange<Int>) {
        (self.minPromptTokens, self.maxPromptTokens) = (tokenWindow.lowerBound, tokenWindow.upperBound)
    }

    public static func normalizeText(_ raw: String) -> String {
        let folded = raw.precomposedStringWithCompatibilityMapping.lowercased()
        var result = String()
        result.reserveCapacity(folded.utf8.count)
        var pendingSpace = false
        for scalar in folded.unicodeScalars {
            if scalar.properties.isWhitespace {
                if !result.isEmpty { pendingSpace = true }
            } else {
                if pendingSpace {
                    result.append(" ")
                    pendingSpace = false
                }
                result.unicodeScalars.append(scalar)
            }
        }
        return result
    }

    public static func normalizedFamilyID(_ raw: String?) -> String? {
        guard let raw else { return nil }
        let normalized = normalizeText(raw)
        return normalized.isEmpty ? nil : normalized
    }

    public static func fingerprint(for rawText: String) -> String {
        CanonicalManifestDigest.sha256Hex(of: Data(normalizeText(rawText).utf8))
    }

    public func validateConfiguration() throws(OpenFrontierDAGError) {
        guard minPromptTokens > 0, minPromptTokens <= maxPromptTokens else {
            throw .invalidTokenWindow(minTokens: minPromptTokens, maxTokens: maxPromptTokens)
        }
    }

    public func validateTokenLength(for probe: OpenFrontierDAGProbe) throws(OpenFrontierDAGError) {
        try validateProbeID(probe.id)
        try validateConfiguration()
        guard (minPromptTokens ... maxPromptTokens).contains(probe.promptTokenCount) else {
            throw .promptTokenCountOutOfBounds(
                probeID: probe.id, tokenCount: probe.promptTokenCount,
                minTokens: minPromptTokens, maxTokens: maxPromptTokens
            )
        }
    }

    public func validate(_ probe: OpenFrontierDAGProbe) throws(OpenFrontierDAGError) -> OpenFrontierValidatedProbe {
        try validateIdentityAndContent(of: probe)
        try validateTokenLength(for: probe)
        let order = try topologicalOrder(for: probe)
        return OpenFrontierValidatedProbe(
            probeID: probe.id, familyID: Self.normalizedFamilyID(probe.familyID),
            promptTokenCount: probe.promptTokenCount, topologicalOrder: order,
            promptFingerprint: Self.fingerprint(for: probe.prompt),
            solutionFingerprint: Self.fingerprint(for: probe.solution)
        )
    }

    public func validateBatch(
        _ probes: [OpenFrontierDAGProbe]
    ) throws(OpenFrontierDAGError) -> [OpenFrontierValidatedProbe] {
        try validateConfiguration()
        try validateProbeBatchIdentity(probes)
        var validated: [OpenFrontierValidatedProbe] = []
        validated.reserveCapacity(probes.count)
        for probe in probes { validated.append(try validate(probe)) }
        return validated
    }

    private func validateProbeID(_ probeID: String) throws(OpenFrontierDAGError) {
        guard !probeID.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else { throw .emptyProbeID }
    }

    private func validateIdentityAndContent(of probe: OpenFrontierDAGProbe) throws(OpenFrontierDAGError) {
        try validateProbeID(probe.id)
        guard !Self.normalizeText(probe.prompt).isEmpty else { throw .emptyPrompt(probeID: probe.id) }
        guard !Self.normalizeText(probe.solution).isEmpty else { throw .emptySolution(probeID: probe.id) }
    }

    private func validateProbeBatchIdentity(_ probes: [OpenFrontierDAGProbe]) throws(OpenFrontierDAGError) {
        var seen = Set<String>()
        seen.reserveCapacity(probes.count)
        for probe in probes {
            try validateIdentityAndContent(of: probe)
            guard seen.insert(probe.id).inserted else { throw .duplicateProbeID(probeID: probe.id) }
        }
    }
}

extension OpenFrontierDAGValidator {
    public func topologicalOrder(for probe: OpenFrontierDAGProbe) throws(OpenFrontierDAGError) -> [String] {
        try validateProbeID(probe.id)
        let graph = try buildIndexedDAG(for: probe)
        let count = graph.sortedIDs.count
        var inDegree = graph.inDegree
        var ready = OpenFrontierMinIntHeap()
        ready.reserveCapacity(count)
        for index in 0 ..< count where inDegree[index] == 0 { ready.push(index) }
        var ordered: [String] = []
        ordered.reserveCapacity(count)
        while let current = ready.popMin() {
            ordered.append(graph.sortedIDs[current])
            for dependent in graph.dependents[current] {
                inDegree[dependent] -= 1
                if inDegree[dependent] == 0 { ready.push(dependent) }
            }
        }
        guard ordered.count == count else {
            throw .cycleDetected(probeID: probe.id, cycleNodeIDs: graph.cycleNodeIDs())
        }
        return ordered
    }

    private func buildIndexedDAG(for probe: OpenFrontierDAGProbe) throws(OpenFrontierDAGError) -> OpenFrontierIndexedDAG {
        guard !probe.nodes.isEmpty else { throw .emptyGraph(probeID: probe.id) }
        var seenIDs = Set<String>()
        seenIDs.reserveCapacity(probe.nodes.count)
        for node in probe.nodes {
            guard !node.id.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
                throw .emptyNodeID(probeID: probe.id)
            }
            guard seenIDs.insert(node.id).inserted else {
                throw .duplicateNodeID(probeID: probe.id, nodeID: node.id)
            }
        }
        let sortedNodes = probe.nodes.sorted { $0.id < $1.id }
        var sortedIDs: [String] = []
        var idToIndex: [String: Int] = [:]
        sortedIDs.reserveCapacity(sortedNodes.count)
        idToIndex.reserveCapacity(sortedNodes.count)
        for (index, node) in sortedNodes.enumerated() {
            sortedIDs.append(node.id)
            idToIndex[node.id] = index
        }
        return try buildAdjacency(probeID: probe.id, sortedNodes: sortedNodes, sortedIDs: sortedIDs, idToIndex: idToIndex)
    }

    private func buildAdjacency(
        probeID: String, sortedNodes: [OpenFrontierDAGNode], sortedIDs: [String], idToIndex: [String: Int]
    ) throws(OpenFrontierDAGError) -> OpenFrontierIndexedDAG {
        let count = sortedNodes.count
        var dependents = Array(repeating: [Int](), count: count)
        var dependencies = Array(repeating: [Int](), count: count)
        var inDegree = Array(repeating: 0, count: count)
        for (nodeIndex, node) in sortedNodes.enumerated() {
            var seenDeps = Set<Int>()
            for depID in node.dependencies {
                guard let depIndex = idToIndex[depID] else {
                    throw .missingDependency(probeID: probeID, nodeID: node.id, dependencyID: depID)
                }
                if seenDeps.insert(depIndex).inserted {
                    dependents[depIndex].append(nodeIndex)
                    dependencies[nodeIndex].append(depIndex)
                    inDegree[nodeIndex] += 1
                }
            }
        }
        return OpenFrontierIndexedDAG(
            sortedIDs: sortedIDs, dependents: dependents, dependencies: dependencies,
            inDegree: inDegree
        )
    }
}

extension OpenFrontierDAGValidator {
    public func connectedComponents(
        of probes: [OpenFrontierDAGProbe]
    ) throws(OpenFrontierDAGError) -> [OpenFrontierConnectedComponent] {
        try validateProbeBatchIdentity(probes)
        guard !probes.isEmpty else { return [] }
        let sortedProbes = probes.sorted { $0.id < $1.id }
        var dsu = OpenFrontierDisjointSet(count: sortedProbes.count)
        var firstByPrompt: [String: Int] = [:]
        var firstBySolution: [String: Int] = [:]
        var firstByFamily: [String: Int] = [:]
        for (index, probe) in sortedProbes.enumerated() {
            unionByKey(Self.fingerprint(for: probe.prompt), index: index, table: &firstByPrompt, dsu: &dsu)
            unionByKey(Self.fingerprint(for: probe.solution), index: index, table: &firstBySolution, dsu: &dsu)
            if let family = Self.normalizedFamilyID(probe.familyID) {
                unionByKey(family, index: index, table: &firstByFamily, dsu: &dsu)
            }
        }
        return materializeComponents(sortedProbes: sortedProbes, dsu: &dsu)
    }

    private func unionByKey(_ key: String, index: Int, table: inout [String: Int], dsu: inout OpenFrontierDisjointSet) {
        if let existing = table[key] { dsu.union(existing, index) } else { table[key] = index }
    }

    private func materializeComponents(
        sortedProbes: [OpenFrontierDAGProbe], dsu: inout OpenFrontierDisjointSet
    ) -> [OpenFrontierConnectedComponent] {
        var groupedIndices: [Int: [Int]] = [:]
        for index in sortedProbes.indices { groupedIndices[dsu.find(index), default: []].append(index) }
        var components: [OpenFrontierConnectedComponent] = []
        components.reserveCapacity(groupedIndices.count)
        for indices in groupedIndices.values {
            let probeIDs = indices.map { sortedProbes[$0].id }
            let families = Set(indices.compactMap { Self.normalizedFamilyID(sortedProbes[$0].familyID) }).sorted()
            let digest = CanonicalManifestDigest.sha256Hex(of: Data(probeIDs.joined(separator: "\u{0}").utf8))
            components.append(OpenFrontierConnectedComponent(
                componentID: "comp-\(digest.prefix(16))", probeIDs: probeIDs, familyIDs: families
            ))
        }
        return components.sorted { $0.probeIDs[0] < $1.probeIDs[0] }
    }
}

extension OpenFrontierDAGValidator {
    public func quarantine(
        evaluationProbes: [OpenFrontierDAGProbe], trainingProbes: [OpenFrontierDAGProbe]
    ) throws(OpenFrontierDAGError) -> OpenFrontierQuarantineReport {
        try validateConfiguration()
        try validateProbeBatchIdentity(trainingProbes)
        try validateProbeBatchIdentity(evaluationProbes)
        for probe in evaluationProbes { _ = try validate(probe) }
        let sortedEval = evaluationProbes.sorted { $0.id < $1.id }
        let components = try connectedComponents(of: sortedEval)
        let trainIndex = buildTrainingIndex(from: trainingProbes)
        let (clean, quarantined) = partitionEvaluationProbes(sortedEval: sortedEval, components: components, trainIndex: trainIndex)
        return OpenFrontierQuarantineReport(
            cleanProbes: clean, quarantinedProbes: quarantined, components: components,
            totalEvaluationCount: evaluationProbes.count, totalTrainingCount: trainingProbes.count
        )
    }

    private func buildTrainingIndex(from trainingProbes: [OpenFrontierDAGProbe]) -> OpenFrontierTrainingIndex {
        var index = OpenFrontierTrainingIndex()
        for probe in trainingProbes.sorted(by: { $0.id < $1.id }) {
            index.byProbeID[probe.id] = probe.id
            index.byPromptFP[Self.fingerprint(for: probe.prompt), default: []].append(probe.id)
            index.bySolutionFP[Self.fingerprint(for: probe.solution), default: []].append(probe.id)
            if let family = Self.normalizedFamilyID(probe.familyID) { index.byFamilyID[family, default: []].append(probe.id) }
        }
        return index
    }

    private func directOverlap(for probe: OpenFrontierDAGProbe, in trainIndex: OpenFrontierTrainingIndex) -> OpenFrontierDirectOverlap? {
        var reasons: [OpenFrontierQuarantineReason] = []
        var matchedIDs = Set<String>()
        if let matchedID = trainIndex.byProbeID[probe.id] {
            reasons.append(.probeIDOverlap)
            matchedIDs.insert(matchedID)
        }
        if let promptMatches = trainIndex.byPromptFP[Self.fingerprint(for: probe.prompt)] {
            reasons.append(.promptFingerprintOverlap)
            matchedIDs.formUnion(promptMatches)
        }
        if let solutionMatches = trainIndex.bySolutionFP[Self.fingerprint(for: probe.solution)] {
            reasons.append(.solutionFingerprintOverlap)
            matchedIDs.formUnion(solutionMatches)
        }
        if let family = Self.normalizedFamilyID(probe.familyID), let familyMatches = trainIndex.byFamilyID[family] {
            reasons.append(.familyOverlap)
            matchedIDs.formUnion(familyMatches)
        }
        guard !reasons.isEmpty else { return nil }
        return OpenFrontierDirectOverlap(reasons: reasons, matchedTrainingIDs: matchedIDs.sorted())
    }

    private func partitionEvaluationProbes(
        sortedEval: [OpenFrontierDAGProbe], components: [OpenFrontierConnectedComponent], trainIndex: OpenFrontierTrainingIndex
    ) -> (clean: [OpenFrontierDAGProbe], quarantined: [OpenFrontierQuarantinedProbe]) {
        var probeByID: [String: OpenFrontierDAGProbe] = [:]
        var directByID: [String: OpenFrontierDirectOverlap] = [:]
        probeByID.reserveCapacity(sortedEval.count)
        for probe in sortedEval {
            probeByID[probe.id] = probe
            if let overlap = directOverlap(for: probe, in: trainIndex) { directByID[probe.id] = overlap }
        }
        var clean: [OpenFrontierDAGProbe] = []
        var quarantined: [OpenFrontierQuarantinedProbe] = []
        for component in components {
            let split = classifyComponent(component, probeByID: probeByID, directByID: directByID)
            clean.append(contentsOf: split.clean)
            quarantined.append(contentsOf: split.quarantined)
        }
        return (clean.sorted { $0.id < $1.id }, quarantined.sorted { $0.probeID < $1.probeID })
    }

    private func classifyComponent(
        _ component: OpenFrontierConnectedComponent,
        probeByID: [String: OpenFrontierDAGProbe],
        directByID: [String: OpenFrontierDirectOverlap]
    ) -> (clean: [OpenFrontierDAGProbe], quarantined: [OpenFrontierQuarantinedProbe]) {
        var componentTrainIDs = Set<String>()
        for probeID in component.probeIDs {
            if let direct = directByID[probeID] { componentTrainIDs.formUnion(direct.matchedTrainingIDs) }
        }
        if componentTrainIDs.isEmpty { return (component.probeIDs.compactMap { probeByID[$0] }, []) }
        let sortedMatches = componentTrainIDs.sorted()
        let quarantined = component.probeIDs.map { probeID in
            let direct = directByID[probeID]
            return OpenFrontierQuarantinedProbe(
                probeID: probeID, componentID: component.componentID,
                reasons: direct?.reasons ?? [.componentTransitiveOverlap],
                matchedTrainingProbeIDs: direct?.matchedTrainingIDs ?? sortedMatches
            )
        }
        return ([], quarantined)
    }
}

private struct OpenFrontierIndexedDAG {
    let sortedIDs: [String]
    let dependents: [[Int]]
    let dependencies: [[Int]]
    let inDegree: [Int]

    private func finishingOrder() -> [Int] {
        var seen = Array(repeating: false, count: sortedIDs.count)
        var stack: [(node: Int, next: Int)] = []
        var order: [Int] = []
        order.reserveCapacity(sortedIDs.count)
        for root in sortedIDs.indices where !seen[root] {
            seen[root] = true
            stack.append((root, 0))
            while let (node, next) = stack.popLast() {
                guard next < dependents[node].count else {
                    order.append(node)
                    continue
                }
                stack.append((node, next + 1))
                let child = dependents[node][next]
                if !seen[child] {
                    seen[child] = true
                    stack.append((child, 0))
                }
            }
        }
        return order
    }

    func cycleNodeIDs() -> [String] {
        var seen = Array(repeating: false, count: sortedIDs.count)
        var cyclic = seen
        var component: [Int] = []
        for root in finishingOrder().reversed() where !seen[root] {
            seen[root] = true
            component.removeAll(keepingCapacity: true)
            component.append(root)
            var cursor = 0
            while cursor < component.count {
                for parent in dependencies[component[cursor]] where !seen[parent] {
                    seen[parent] = true
                    component.append(parent)
                }
                cursor += 1
            }
            if component.count > 1 || dependencies[root].contains(root) {
                for node in component { cyclic[node] = true }
            }
        }
        return sortedIDs.indices.compactMap { cyclic[$0] ? sortedIDs[$0] : nil }
    }
}

private struct OpenFrontierTrainingIndex {
    var byProbeID: [String: String] = [:]
    var byPromptFP: [String: [String]] = [:]
    var bySolutionFP: [String: [String]] = [:]
    var byFamilyID: [String: [String]] = [:]
}

private struct OpenFrontierDirectOverlap {
    let reasons: [OpenFrontierQuarantineReason]
    let matchedTrainingIDs: [String]
}

private struct OpenFrontierMinIntHeap {
    private var storage: [Int] = []
    mutating func reserveCapacity(_ count: Int) { storage.reserveCapacity(count) }

    mutating func push(_ value: Int) {
        storage.append(value)
        siftUp(from: storage.count - 1)
    }

    mutating func popMin() -> Int? {
        guard !storage.isEmpty else { return nil }
        if storage.count == 1 { return storage.removeLast() }
        let minimum = storage[0]
        storage[0] = storage.removeLast()
        siftDown(from: 0)
        return minimum
    }

    private mutating func siftUp(from index: Int) {
        var child = index
        while child > 0 {
            let parent = (child - 1) / 2
            guard storage[child] < storage[parent] else { break }
            storage.swapAt(child, parent)
            child = parent
        }
    }

    private mutating func siftDown(from index: Int) {
        var parent = index
        let count = storage.count
        while true {
            let left = parent * 2 + 1
            let right = left + 1
            var smallest = parent
            if left < count, storage[left] < storage[smallest] { smallest = left }
            if right < count, storage[right] < storage[smallest] { smallest = right }
            guard smallest != parent else { break }
            storage.swapAt(parent, smallest)
            parent = smallest
        }
    }
}

private struct OpenFrontierDisjointSet {
    private var parent: [Int]
    private var rank: [Int]

    init(count: Int) {
        (self.parent, self.rank) = (Array(0 ..< count), Array(repeating: 0, count: count))
    }

    mutating func find(_ element: Int) -> Int {
        var root = element
        while parent[root] != root { root = parent[root] }
        var current = element
        while parent[current] != root {
            let next = parent[current]
            parent[current] = root
            current = next
        }
        return root
    }

    mutating func union(_ first: Int, _ second: Int) {
        let rootA = find(first)
        let rootB = find(second)
        guard rootA != rootB else { return }
        if rank[rootA] < rank[rootB] {
            parent[rootA] = rootB
        } else if rank[rootA] > rank[rootB] {
            parent[rootB] = rootA
        } else {
            parent[rootB] = rootA
            rank[rootA] += 1
        }
    }
}

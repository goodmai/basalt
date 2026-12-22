import Foundation

public enum DistillationLossKind: String, Sendable, Codable, CaseIterable, Identifiable {
    case kl, jsd, srkl

    public var id: String { rawValue }
    public var titleKey: String { "studio.distill.loss.\(rawValue)" }
}

public enum DistillationStudioValidationError: Error, Sendable, Equatable {
    case emptyTeacherModel, emptyStudentModel, zeroTotalLossWeight
    case invalidModelReference(String)
    case nonFiniteWeight(DistillationLossKind), negativeWeight(DistillationLossKind)
    case invalidOnPolicyFraction(Double), invalidTemperature(Double)
    case invalidDiLoCoInnerSteps(Int), invalidDiLoCoStatus(String)
}

public struct DistillationLossWeights: Sendable, Codable, Equatable {
    public var kl: Double
    public var jsd: Double
    public var srkl: Double

    public init(kl: Double = 0.5, jsd: Double = 0.25, srkl: Double = 0.25) {
        (self.kl, self.jsd, self.srkl) = (kl, jsd, srkl)
    }

    public var total: Double { kl + jsd + srkl }

    public func weight(for kind: DistillationLossKind) -> Double {
        switch kind {
        case .kl: kl
        case .jsd: jsd
        case .srkl: srkl
        }
    }

    public func validate() throws(DistillationStudioValidationError) {
        for kind in DistillationLossKind.allCases {
            let value = weight(for: kind)
            if !value.isFinite { throw .nonFiniteWeight(kind) }
            if value < 0 { throw .negativeWeight(kind) }
        }
        if !total.isFinite || total <= 0 { throw .zeroTotalLossWeight }
    }

    public func normalized() throws(DistillationStudioValidationError) -> DistillationLossWeights {
        try validate()
        let sum = total
        return DistillationLossWeights(kl: kl / sum, jsd: jsd / sum, srkl: srkl / sum)
    }
}

public struct DistillationObjective: Sendable, Codable, Equatable {
    public static let temperatureRange: ClosedRange<Double> = 0.05 ... 20.0
    public var lossWeights: DistillationLossWeights
    public var temperature: Double
    public var onPolicyFraction: Double

    public init(lossWeights: DistillationLossWeights = DistillationLossWeights(), temperature: Double = 2.0, onPolicyFraction: Double = 0.25) {
        (self.lossWeights, self.temperature, self.onPolicyFraction) = (lossWeights, temperature, onPolicyFraction)
    }

    public func validate() throws(DistillationStudioValidationError) {
        try lossWeights.validate()
        guard temperature.isFinite, Self.temperatureRange.contains(temperature) else { throw .invalidTemperature(temperature) }
        guard onPolicyFraction.isFinite, (0.0 ... 1.0).contains(onPolicyFraction) else { throw .invalidOnPolicyFraction(onPolicyFraction) }
    }
}

public enum PHOTONCompressionMode: String, Sendable, Codable, CaseIterable, Identifiable {
    case none
    case photon4x = "PHOTON-4x"
    case photon16x = "PHOTON-16x"

    public var id: String { rawValue }
    public var compressionFactor: Int {
        switch self { case .none: 1; case .photon4x: 4; case .photon16x: 16 }
    }
    public var titleKey: String {
        switch self { case .none: "studio.photon.mode.none"; case .photon4x: "studio.photon.mode.4x"; case .photon16x: "studio.photon.mode.16x" }
    }
}

public struct PHOTONFeatureFlags: Sendable, Codable, Equatable {
    public var photonMode: PHOTONCompressionMode
    public var jepaAlignmentEnabled: Bool
    public var sparseCopyBankEnabled: Bool

    public init(photonMode: PHOTONCompressionMode = .photon4x, jepaAlignmentEnabled: Bool = false, sparseCopyBankEnabled: Bool = false) {
        (self.photonMode, self.jepaAlignmentEnabled, self.sparseCopyBankEnabled) = (photonMode, jepaAlignmentEnabled, sparseCopyBankEnabled)
    }
}

public enum ColabAccelerator: String, Sendable, Codable, CaseIterable, Identifiable {
    case l4, a100, h100, g4

    public var id: String { rawValue }
    public var displayName: String { rawValue.uppercased() }
    public var vramGiB: Int {
        switch self { case .l4: 24; case .a100, .h100: 80; case .g4: 96 }
    }
    public var vramLabel: String { "\(vramGiB) GiB" }
}

public enum DiLoCoSyncPhase: String, Sendable, Codable, Equatable, CaseIterable {
    case idle, connecting, localInnerLoop, outerAllReduce, completed, failed

    public var titleKey: String {
        switch self {
        case .idle: "studio.colab.phase.idle"
        case .connecting: "studio.colab.phase.connecting"
        case .localInnerLoop: "studio.colab.phase.local_inner_loop"
        case .outerAllReduce: "studio.colab.phase.outer_all_reduce"
        case .completed: "studio.colab.phase.completed"
        case .failed: "studio.colab.phase.failed"
        }
    }
}

public struct DiLoCoStepProgress: Sendable, Codable, Equatable {
    public var outerStep: Int
    public var totalOuterSteps: Int
    public var activeWorkers: Int

    public init(outerStep: Int = 0, totalOuterSteps: Int = 0, activeWorkers: Int = 0) {
        (self.outerStep, self.totalOuterSteps, self.activeWorkers) = (outerStep, totalOuterSteps, activeWorkers)
    }

    public var fraction: Double {
        guard totalOuterSteps > 0 else { return 0 }
        return min(1.0, max(0.0, Double(outerStep) / Double(totalOuterSteps)))
    }
}

public struct DiLoCoRemoteStatus: Sendable, Codable, Equatable {
    public static let maxETASeconds: Double = 315_360_000

    public var phase: DiLoCoSyncPhase
    public var progress: DiLoCoStepProgress
    public var usedVRAMGiB: Double
    public var totalVRAMGiB: Double
    public var etaSeconds: Double?
    public var lastError: String?

    public init(
        phase: DiLoCoSyncPhase = .idle,
        progress: DiLoCoStepProgress = DiLoCoStepProgress(),
        usedVRAMGiB: Double = 0,
        totalVRAMGiB: Double = Double(ColabAccelerator.h100.vramGiB),
        etaSeconds: Double? = nil,
        lastError: String? = nil
    ) {
        (self.phase, self.progress, self.usedVRAMGiB, self.totalVRAMGiB, self.etaSeconds, self.lastError) =
            (phase, progress, usedVRAMGiB, totalVRAMGiB, etaSeconds, lastError)
    }

    public var formattedVRAM: String {
        guard usedVRAMGiB.isFinite, totalVRAMGiB.isFinite, usedVRAMGiB >= 0, totalVRAMGiB >= 0 else { return "-- GiB" }
        return String(format: "%.1f / %.1f GiB", usedVRAMGiB, totalVRAMGiB)
    }

    public var formattedETA: String {
        guard let etaSeconds, etaSeconds.isFinite, etaSeconds >= 0,
              let rounded = Int(exactly: etaSeconds.rounded()) else { return "--" }
        let hours = rounded / 3600
        let minutes = (rounded % 3600) / 60
        let seconds = rounded % 60
        let mm = minutes < 10 ? "0\(minutes)" : "\(minutes)"
        let ss = seconds < 10 ? "0\(seconds)" : "\(seconds)"
        return hours > 0 ? "\(hours):\(mm):\(ss)" : "\(mm):\(ss)"
    }

    public func validate() throws(DistillationStudioValidationError) {
        guard progress.outerStep >= 0, progress.totalOuterSteps >= 0 else { throw .invalidDiLoCoStatus("negative outer steps") }
        if progress.totalOuterSteps > 0 && progress.outerStep > progress.totalOuterSteps {
            throw .invalidDiLoCoStatus("outer step exceeds total")
        }
        guard progress.activeWorkers >= 0 else { throw .invalidDiLoCoStatus("negative worker count") }
        guard usedVRAMGiB.isFinite, totalVRAMGiB.isFinite, usedVRAMGiB >= 0, totalVRAMGiB >= 0 else {
            throw .invalidDiLoCoStatus("invalid VRAM telemetry")
        }
        if totalVRAMGiB > 0 && usedVRAMGiB > totalVRAMGiB { throw .invalidDiLoCoStatus("used VRAM exceeds total") }
        if let etaSeconds {
            guard etaSeconds.isFinite, etaSeconds >= 0, etaSeconds <= Self.maxETASeconds,
                  Int(exactly: etaSeconds.rounded()) != nil else {
                throw .invalidDiLoCoStatus("invalid ETA")
            }
        }
    }
}

public struct ColabDiLoCoConfig: Sendable, Codable, Equatable {
    public static let innerStepsRange: ClosedRange<Int> = 1 ... 512
    public var accelerator: ColabAccelerator
    public var dilocoInnerSteps: Int
    public var remoteStatus: DiLoCoRemoteStatus

    public init(accelerator: ColabAccelerator = .h100, dilocoInnerSteps: Int = 32, remoteStatus: DiLoCoRemoteStatus = DiLoCoRemoteStatus()) {
        (self.accelerator, self.dilocoInnerSteps, self.remoteStatus) = (accelerator, dilocoInnerSteps, remoteStatus)
    }

    public func validate() throws(DistillationStudioValidationError) {
        guard Self.innerStepsRange.contains(dilocoInnerSteps) else { throw .invalidDiLoCoInnerSteps(dilocoInnerSteps) }
        try remoteStatus.validate()
    }
}

public struct DistillationStudioConfig: Sendable, Codable, Equatable {
    public var teacherModel: String
    public var studentModel: String
    public var objective: DistillationObjective
    public var features: PHOTONFeatureFlags
    public var colab: ColabDiLoCoConfig

    public init(
        teacherModel: String = "mlx-community/gemma-4-27B-it-qat-4bit",
        studentModel: String = "goodmai/gemma-4-12b-it-PHOTON-4x-MLX",
        objective: DistillationObjective = DistillationObjective(),
        features: PHOTONFeatureFlags = PHOTONFeatureFlags(),
        colab: ColabDiLoCoConfig = ColabDiLoCoConfig()
    ) {
        (self.teacherModel, self.studentModel, self.objective, self.features, self.colab) =
            (teacherModel, studentModel, objective, features, colab)
    }

    public func validate() throws(DistillationStudioValidationError) {
        let teacher = teacherModel.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !teacher.isEmpty else { throw .emptyTeacherModel }
        guard !teacherModel.unicodeScalars.contains(where: CharacterSet.newlines.contains), !teacher.contains("${") else {
            throw .invalidModelReference("teacher")
        }
        let student = studentModel.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !student.isEmpty else { throw .emptyStudentModel }
        guard !studentModel.unicodeScalars.contains(where: CharacterSet.newlines.contains), !student.contains("${") else {
            throw .invalidModelReference("student")
        }
        try objective.validate()
        try colab.validate()
    }
}

public enum ComposeBlockKind: String, Sendable, Codable, CaseIterable, Identifiable {
    case model, router, tool, guardrail, rag, output

    public var id: String { rawValue }
    public var titleKey: String { "studio.compose.block.\(rawValue)" }
    public var symbolName: String {
        switch self {
        case .model: "cpu"; case .router: "arrow.triangle.branch"; case .tool: "wrench.and.screwdriver"
        case .guardrail: "shield.checkered"; case .rag: "books.vertical"; case .output: "flag.checkered"
        }
    }
    public var composeStepType: GraphStepType {
        switch self {
        case .model, .output: .model; case .router: .decide; case .tool: .tool
        case .guardrail: .approve; case .rag: .memory
        }
    }
}

public struct ComposeBlockNode: Sendable, Codable, Equatable, Identifiable {
    public var id: String
    public var kind: ComposeBlockKind
    public var label: String
    public var modelOrRef: String
    public var enableThinking: Bool?
    public var x: Double
    public var y: Double

    public init(id: String, kind: ComposeBlockKind, label: String, modelOrRef: String = "", x: Double = 0, y: Double = 0) {
        (self.id, self.kind, self.label, self.modelOrRef, self.x, self.y) = (id, kind, label, modelOrRef, x, y)
    }
}

public struct ComposeBlockEdge: Sendable, Codable, Equatable, Identifiable {
    public var id: String
    public var from: String
    public var to: String
    public var condition: String?

    public init(id: String? = nil, from: String, to: String, condition: String? = nil) {
        self.id = id ?? "\(from)->\(to)"
        (self.from, self.to, self.condition) = (from, to, condition)
    }
}

public enum ComposeBlockValidationError: Sendable, Equatable {
    case emptyGraph, emptyNodeID
    case invalidNodeID(String)
    case unsupportedThinkingPolicy(String)
    case duplicateNodeID(String), invalidNodePosition(String), selfLoop(String)
    case danglingEdge(edgeID: String, missingNodeID: String)
    case duplicateEdge(from: String, to: String)
    case cycleDetected(nodes: [String])
}

public enum ComposeBlockValidationWarning: Sendable, Codable, Equatable {
    case missingOutputNode
    case multipleOutputNodes([String])
    case disconnectedNode(String)
    case emptyReference(nodeID: String)
}

public struct ComposeBlockValidationReport: Sendable, Equatable {
    public var orderedNodeIDs: [String]
    public var errors: [ComposeBlockValidationError]
    public var warnings: [ComposeBlockValidationWarning]

    public init(orderedNodeIDs: [String] = [], errors: [ComposeBlockValidationError] = [], warnings: [ComposeBlockValidationWarning] = []) {
        (self.orderedNodeIDs, self.errors, self.warnings) = (orderedNodeIDs, errors, warnings)
    }

    public var isAcyclic: Bool {
        !errors.contains { if case .cycleDetected = $0 { true } else { false } }
    }
    public var isValid: Bool { errors.isEmpty }
}

public enum ComposeBlockCompileError: Error, Sendable, Equatable {
    case validationFailed([ComposeBlockValidationError])
    case missingOutputNode
    case missingModelNode
    case invalidNodeReference(nodeID: String, reason: String)
    case invalidPresetMetadata
    case containsSecret
    case invalidDistillation(DistillationStudioValidationError)
}

public struct SimplePresetPromotionPayload: Sendable, Codable, Equatable {
    public var presetID: String
    public var displayName: String
    public var primaryModel: String?
    public var composeYAML: String
    public var nodeCount: Int
    public var warnings: [ComposeBlockValidationWarning]

    public init(presetID: String, displayName: String, primaryModel: String?, composeYAML: String, nodeCount: Int, warnings: [ComposeBlockValidationWarning]) {
        (self.presetID, self.displayName, self.primaryModel, self.composeYAML, self.nodeCount, self.warnings) =
            (presetID, displayName, primaryModel, composeYAML, nodeCount, warnings)
    }
}

public enum ComposeBlockYAMLEscaper {
    public static func scalar(_ text: String) -> String {
        let asciiEscaped = ComposeGraphLifter.yamlScalar(text)
        var out = ""
        out.reserveCapacity(asciiEscaped.count)
        for scalar in asciiEscaped.unicodeScalars {
            switch scalar.value {
            case 0x80 ... 0x9F: out += "\\x\(String(scalar.value, radix: 16, uppercase: false))"
            case 0x2028: out += "\\u2028"
            case 0x2029: out += "\\u2029"
            default: out.unicodeScalars.append(scalar)
            }
        }
        return out
    }

    public static func key(_ key: String) -> String {
        let candidate = ComposeGraphLifter.yamlKey(key)
        return candidate.hasPrefix("\"") ? scalar(key) : candidate
    }
}

public struct ComposeBlockGraph: Sendable, Codable, Equatable {
    public var nodes: [ComposeBlockNode]
    public var edges: [ComposeBlockEdge]

    public init(nodes: [ComposeBlockNode] = [], edges: [ComposeBlockEdge] = []) {
        (self.nodes, self.edges) = (nodes, edges)
    }

    public static var starterTemplate: ComposeBlockGraph {
        ComposeBlockGraph(
            nodes: [
                ComposeBlockNode(id: "rag_lookup", kind: .rag, label: "Knowledge Base", modelOrRef: "semantic_cache", x: 90, y: 120),
                ComposeBlockNode(id: "primary_llm", kind: .model, label: "Answer Model", modelOrRef: "mlx-community/gemma-4-12B-it-qat-4bit", x: 270, y: 120),
                ComposeBlockNode(id: "safety_gate", kind: .guardrail, label: "Safety Guard", modelOrRef: "default-policy", x: 450, y: 120),
                ComposeBlockNode(id: "final_out", kind: .output, label: "Response", modelOrRef: "text", x: 630, y: 120),
            ],
            edges: [
                ComposeBlockEdge(from: "rag_lookup", to: "primary_llm"),
                ComposeBlockEdge(from: "primary_llm", to: "safety_gate"),
                ComposeBlockEdge(from: "safety_gate", to: "final_out"),
            ]
        )
    }

    public func validate() -> ComposeBlockValidationReport {
        var errors: [ComposeBlockValidationError] = []
        guard !nodes.isEmpty else {
            return ComposeBlockValidationReport(errors: [.emptyGraph], warnings: [.missingOutputNode])
        }
        let nodeByID = validateNodes(into: &errors)
        let (adjacency, indegree, degreeCount) = validateEdges(nodeByID: nodeByID, into: &errors)
        let ordered = runKahnSort(nodeIDs: nodeByID.keys.sorted(), adjacency: adjacency, indegree: indegree, into: &errors)
        return ComposeBlockValidationReport(orderedNodeIDs: ordered, errors: errors, warnings: collectWarnings(nodeByID: nodeByID, degreeCount: degreeCount))
    }

    public func topologicalOrder() throws(ComposeBlockCompileError) -> [ComposeBlockNode] {
        let report = validate()
        guard report.isValid else { throw .validationFailed(report.errors) }
        let map = Dictionary(nodes.map { ($0.id, $0) }, uniquingKeysWith: { first, _ in first })
        var ordered: [ComposeBlockNode] = []
        ordered.reserveCapacity(report.orderedNodeIDs.count)
        for id in report.orderedNodeIDs {
            if let node = map[id] { ordered.append(node) }
        }
        return ordered
    }

    public func compileComposeV3YAML(name: String, distillation: DistillationStudioConfig? = nil) throws(ComposeBlockCompileError) -> String {
        try compiled(name: name, distillation: distillation).yaml
    }

    private func compiled(
        name: String, distillation: DistillationStudioConfig?
    ) throws(ComposeBlockCompileError) -> (yaml: String, primaryModel: String?) {
        let ordered = try topologicalOrder()
        if let distillation {
            do { try distillation.validate() } catch { throw .invalidDistillation(error) }
        }
        return try ComposeBlockYAMLCompiler.compile(name: name, ordered: ordered, edges: edges, distillation: distillation)
    }

    public func promoteToSimple(presetID: String, displayName: String, distillation: DistillationStudioConfig? = nil) throws(ComposeBlockCompileError) -> SimplePresetPromotionPayload {
        let cleanID = presetID.trimmingCharacters(in: .whitespacesAndNewlines)
        let cleanTitle = displayName.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !cleanID.isEmpty, !cleanTitle.isEmpty else { throw .invalidPresetMetadata }
        guard SecretRedactor.redact(cleanID) == cleanID, SecretRedactor.redact(cleanTitle) == cleanTitle else {
            throw .containsSecret
        }
        let report = validate()
        guard report.isValid else { throw .validationFailed(report.errors) }
        guard nodes.contains(where: { $0.kind == .output }) else { throw .missingOutputNode }
        let (yaml, primaryModel) = try compiled(name: cleanID, distillation: distillation)
        return SimplePresetPromotionPayload(presetID: cleanID, displayName: cleanTitle, primaryModel: primaryModel, composeYAML: yaml, nodeCount: nodes.count, warnings: report.warnings)
    }
}

private extension ComposeBlockGraph {
    static func isValidComposeStepID(_ id: String) -> Bool {
        !id.isEmpty && !id.hasPrefix("$") && id.allSatisfy { $0.isLetter || $0.isNumber || $0 == "_" || $0 == "-" }
    }

    func validateNodes(into errors: inout [ComposeBlockValidationError]) -> [String: ComposeBlockNode] {
        var map: [String: ComposeBlockNode] = [:]
        var duplicates: Set<String> = []
        for node in nodes {
            if node.id.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty { errors.append(.emptyNodeID); continue }
            if !Self.isValidComposeStepID(node.id) { errors.append(.invalidNodeID(node.id)); continue }
            if map[node.id] != nil {
                if duplicates.insert(node.id).inserted { errors.append(.duplicateNodeID(node.id)) }
                continue
            }
            map[node.id] = node
            if node.enableThinking != nil, node.kind.composeStepType != .model {
                errors.append(.unsupportedThinkingPolicy(node.id))
            }
            if !node.x.isFinite || !node.y.isFinite { errors.append(.invalidNodePosition(node.id)) }
        }
        return map
    }

    func validateEdges(nodeByID: [String: ComposeBlockNode], into errors: inout [ComposeBlockValidationError]) -> (adjacency: [String: [String]], indegree: [String: Int], degreeCount: [String: Int]) {
        var adjacency: [String: [String]] = Dictionary(nodeByID.keys.map { ($0, []) }, uniquingKeysWith: { first, _ in first })
        var indegree: [String: Int] = Dictionary(nodeByID.keys.map { ($0, 0) }, uniquingKeysWith: { first, _ in first })
        var degreeCount = indegree
        var seenPairs: Set<String> = []
        for edge in edges {
            if edge.from == edge.to { errors.append(.selfLoop(edge.from)); continue }
            guard nodeByID[edge.from] != nil else { errors.append(.danglingEdge(edgeID: edge.id, missingNodeID: edge.from)); continue }
            guard nodeByID[edge.to] != nil else { errors.append(.danglingEdge(edgeID: edge.id, missingNodeID: edge.to)); continue }
            guard seenPairs.insert("\(edge.from)\0\(edge.to)").inserted else { errors.append(.duplicateEdge(from: edge.from, to: edge.to)); continue }
            adjacency[edge.from, default: []].append(edge.to)
            indegree[edge.to, default: 0] += 1
            degreeCount[edge.from, default: 0] += 1
            degreeCount[edge.to, default: 0] += 1
        }
        for key in adjacency.keys { adjacency[key]?.sort() }
        return (adjacency, indegree, degreeCount)
    }

    func runKahnSort(nodeIDs: [String], adjacency: [String: [String]], indegree initialIndegree: [String: Int], into errors: inout [ComposeBlockValidationError]) -> [String] {
        var indegree = initialIndegree
        var ready = nodeIDs.filter { (indegree[$0] ?? 0) == 0 }
        var ordered: [String] = []
        ordered.reserveCapacity(nodeIDs.count)
        while !ready.isEmpty {
            let current = ready.removeFirst()
            ordered.append(current)
            for next in adjacency[current] ?? [] {
                let remaining = (indegree[next] ?? 1) - 1
                indegree[next] = remaining
                if remaining == 0 {
                    var idx = ready.startIndex
                    while idx < ready.endIndex && ready[idx] < next { ready.formIndex(after: &idx) }
                    ready.insert(next, at: idx)
                }
            }
        }
        guard ordered.count == nodeIDs.count else {
            let visited = Set(ordered)
            errors.append(.cycleDetected(nodes: nodeIDs.filter { !visited.contains($0) }))
            return []
        }
        return ordered
    }

    func collectWarnings(nodeByID: [String: ComposeBlockNode], degreeCount: [String: Int]) -> [ComposeBlockValidationWarning] {
        var warnings: [ComposeBlockValidationWarning] = []
        let sortedIDs = nodeByID.keys.sorted()
        let outputs = sortedIDs.filter { nodeByID[$0]?.kind == .output }
        if outputs.isEmpty { warnings.append(.missingOutputNode) }
        else if outputs.count > 1 { warnings.append(.multipleOutputNodes(outputs)) }
        for id in sortedIDs {
            guard let node = nodeByID[id] else { continue }
            if nodeByID.count > 1 && (degreeCount[id] ?? 0) == 0 { warnings.append(.disconnectedNode(id)) }
            if node.kind != .output && node.modelOrRef.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                warnings.append(.emptyReference(nodeID: id))
            }
        }
        return warnings
    }
}

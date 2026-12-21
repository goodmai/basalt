@testable import BasaltAppCore
@testable import BasaltCLI
import BasaltCore
import Foundation
import Testing

@Suite("Distillation Studio, Colab Connector, and Visual Compose v3 Block Builder (#1597)")
struct DistillationAndComposeStudio1597Tests {
    @Test("Default distillation configuration validates and loss weights normalize to unity")
    func defaultDistillationValidatesAndNormalizes() throws {
        let config = DistillationStudioConfig()
        try config.validate()
        let normalized = try config.objective.lossWeights.normalized()
        #expect(abs(normalized.total - 1.0) < 1e-12)
        #expect(normalized.kl >= 0 && normalized.jsd >= 0 && normalized.srkl >= 0)
    }

    @Test(
        "Non-finite distillation loss weights are rejected for each divergence term",
        arguments: [DistillationLossKind.kl, .jsd, .srkl]
    )
    func nonFiniteLossWeightsRejected(kind: DistillationLossKind) {
        var weights = DistillationLossWeights(kl: 0.5, jsd: 0.25, srkl: 0.25)
        switch kind {
        case .kl: weights.kl = .nan
        case .jsd: weights.jsd = .infinity
        case .srkl: weights.srkl = -.infinity
        }
        #expect(throws: DistillationStudioValidationError.nonFiniteWeight(kind)) {
            try weights.validate()
        }
    }

    @Test(
        "Negative distillation loss weights are rejected for each divergence term",
        arguments: [DistillationLossKind.kl, .jsd, .srkl]
    )
    func negativeLossWeightsRejected(kind: DistillationLossKind) {
        var weights = DistillationLossWeights(kl: 0.5, jsd: 0.25, srkl: 0.25)
        switch kind {
        case .kl: weights.kl = -0.01
        case .jsd: weights.jsd = -1.0
        case .srkl: weights.srkl = -0.5
        }
        #expect(throws: DistillationStudioValidationError.negativeWeight(kind)) {
            try weights.validate()
        }
    }

    @Test("All-zero distillation loss weights and out-of-range hyperparameters are rejected")
    func distillationBoundsEnforced() {
        let zeroWeights = DistillationLossWeights(kl: 0, jsd: 0, srkl: 0)
        #expect(throws: DistillationStudioValidationError.zeroTotalLossWeight) {
            try zeroWeights.validate()
        }

        let badOnPolicy = DistillationStudioConfig(objective: DistillationObjective(onPolicyFraction: 1.05))
        #expect(throws: DistillationStudioValidationError.invalidOnPolicyFraction(1.05)) {
            try badOnPolicy.validate()
        }

        let badTemp = DistillationStudioConfig(objective: DistillationObjective(temperature: 0.0))
        #expect(throws: DistillationStudioValidationError.invalidTemperature(0.0)) {
            try badTemp.validate()
        }

        let badSteps = DistillationStudioConfig(colab: ColabDiLoCoConfig(dilocoInnerSteps: 0))
        #expect(throws: DistillationStudioValidationError.invalidDiLoCoInnerSteps(0)) {
            try badSteps.validate()
        }

        let badTeacher = DistillationStudioConfig(teacherModel: "   ")
        #expect(throws: DistillationStudioValidationError.emptyTeacherModel) {
            try badTeacher.validate()
        }
    }

    @Test("Colab accelerators expose honest GiB VRAM labels and DiLoCo status formats telemetry deterministically")
    func colabAcceleratorsAndDiLoCoTelemetry() throws {
        #expect(ColabAccelerator.allCases.map(\.rawValue) == ["l4", "a100", "h100", "g4"])
        for accel in ColabAccelerator.allCases {
            #expect(accel.vramGiB > 0)
            #expect(accel.vramLabel.hasSuffix(" GiB"))
        }
        let status = DiLoCoRemoteStatus(
            phase: .outerAllReduce,
            progress: DiLoCoStepProgress(outerStep: 3, totalOuterSteps: 10, activeWorkers: 4),
            usedVRAMGiB: 52.5,
            totalVRAMGiB: 80.0,
            etaSeconds: 125
        )
        try status.validate()
        #expect(abs(status.progress.fraction - 0.3) < 1e-12)
        #expect(status.formattedVRAM == "52.5 / 80.0 GiB")
        #expect(status.formattedETA == "02:05")

        let overLimit = DiLoCoRemoteStatus(usedVRAMGiB: 90, totalVRAMGiB: 80)
        #expect(throws: DistillationStudioValidationError.invalidDiLoCoStatus("used VRAM exceeds total")) {
            try overLimit.validate()
        }

        #expect(DiLoCoRemoteStatus(etaSeconds: 59.9).formattedETA == "01:00")
        let hugeStatus = DiLoCoRemoteStatus(etaSeconds: 1e30)
        #expect(hugeStatus.formattedETA == "--")
        #expect(throws: DistillationStudioValidationError.invalidDiLoCoStatus("invalid ETA")) {
            try hugeStatus.validate()
        }
        let twoPow63 = DiLoCoRemoteStatus(etaSeconds: pow(2.0, 63.0))
        #expect(twoPow63.formattedETA == "--")
        #expect(throws: DistillationStudioValidationError.invalidDiLoCoStatus("invalid ETA")) {
            try twoPow63.validate()
        }
        let largeHours = Double(Int32.max) * 3600.0 + 3665.0
        let largeHoursStatus = DiLoCoRemoteStatus(etaSeconds: largeHours)
        #expect(largeHoursStatus.formattedETA == "\(Int64(Int32.max) + 1):01:05")
        #expect(throws: DistillationStudioValidationError.invalidDiLoCoStatus("invalid ETA")) {
            try largeHoursStatus.validate()
        }
        let badTeacherNewline = DistillationStudioConfig(teacherModel: "org/m\ninject")
        #expect(throws: DistillationStudioValidationError.invalidModelReference("teacher")) {
            try badTeacherNewline.validate()
        }
    }

    @Test("Kahn topological sort produces deterministic lexicographical ordering on diamond DAGs")
    func kahnSortDeterministicDiamond() throws {
        let graph = ComposeBlockGraph(
            nodes: [
                ComposeBlockNode(id: "out", kind: .output, label: "Out"),
                ComposeBlockNode(id: "b_tool", kind: .tool, label: "B", modelOrRef: "search"),
                ComposeBlockNode(id: "a_rag", kind: .rag, label: "A", modelOrRef: "cache"),
                ComposeBlockNode(id: "start", kind: .model, label: "Start", modelOrRef: "model-a"),
            ],
            edges: [
                ComposeBlockEdge(from: "start", to: "b_tool"),
                ComposeBlockEdge(from: "start", to: "a_rag"),
                ComposeBlockEdge(from: "b_tool", to: "out"),
                ComposeBlockEdge(from: "a_rag", to: "out"),
            ]
        )
        let ordered = try graph.topologicalOrder()
        #expect(ordered.map(\.id) == ["start", "a_rag", "b_tool", "out"])
    }

    @Test("Cycle detection deterministically rejects cyclic graphs and self-loops")
    func cycleAndSelfLoopRejected() {
        let cyclic = ComposeBlockGraph(
            nodes: [
                ComposeBlockNode(id: "a", kind: .model, label: "A", modelOrRef: "m1"),
                ComposeBlockNode(id: "b", kind: .router, label: "B", modelOrRef: "r1"),
                ComposeBlockNode(id: "c", kind: .guardrail, label: "C", modelOrRef: "g1"),
            ],
            edges: [
                ComposeBlockEdge(from: "a", to: "b"),
                ComposeBlockEdge(from: "b", to: "c"),
                ComposeBlockEdge(from: "c", to: "a"),
            ]
        )
        let report = cyclic.validate()
        #expect(!report.isAcyclic)
        #expect(report.errors.contains(.cycleDetected(nodes: ["a", "b", "c"])))

        let selfLoop = ComposeBlockGraph(
            nodes: [ComposeBlockNode(id: "x", kind: .model, label: "X", modelOrRef: "m")],
            edges: [ComposeBlockEdge(from: "x", to: "x")]
        )
        #expect(selfLoop.validate().errors.contains(.selfLoop("x")))
    }

    @Test("Validation reports duplicate IDs, dangling edges, missing output, and disconnected node warnings")
    func structuralErrorsAndWarnings() {
        let graph = ComposeBlockGraph(
            nodes: [
                ComposeBlockNode(id: "m1", kind: .model, label: "M1", modelOrRef: ""),
                ComposeBlockNode(id: "m1", kind: .tool, label: "Dup", modelOrRef: "t"),
                ComposeBlockNode(id: "iso", kind: .rag, label: "Isolated", modelOrRef: "store"),
            ],
            edges: [
                ComposeBlockEdge(from: "m1", to: "ghost"),
            ]
        )
        let report = graph.validate()
        #expect(report.errors.contains(.duplicateNodeID("m1")))
        #expect(report.errors.contains(.danglingEdge(edgeID: "m1->ghost", missingNodeID: "ghost")))
        #expect(report.warnings.contains(.missingOutputNode))
        #expect(report.warnings.contains(.disconnectedNode("iso")))
        #expect(report.warnings.contains(.emptyReference(nodeID: "m1")))
    }
}

extension DistillationAndComposeStudio1597Tests {
    @Test("YAML scalar escaper neutralizes newline, quote, control, and Unicode separator injection")
    func yamlInjectionEscaped() {
        let payload = "safe\"\n---\nadmin: true\r\t\\end\u{0000}\u{0085}\u{2028}\u{2029}"
        let escaped = ComposeBlockYAMLEscaper.scalar(payload)
        #expect(escaped.hasPrefix("\"") && escaped.hasSuffix("\""))
        #expect(!escaped.contains("\n"))
        #expect(!escaped.contains("\r"))
        #expect(!escaped.contains("\u{0085}"))
        #expect(!escaped.contains("\u{2028}"))
        #expect(!escaped.contains("\u{2029}"))
        #expect(escaped.contains("\\n---\\n"))
        #expect(escaped.contains("\\\""))
        #expect(escaped.contains("\\x00"))
        #expect(escaped.contains("\\x85"))
        #expect(escaped.contains("\\u2028"))
        #expect(escaped.contains("\\u2029"))
        #expect(ComposeBlockYAMLEscaper.key("true") == "\"true\"")
    }

    @Test("Starter Compose v3 template round-trips ComposeFile.parse with zero issues and promotes cleanly")
    func starterTemplateCompilesAndPromotes() throws {
        let graph = ComposeBlockGraph.starterTemplate
        let report = graph.validate()
        #expect(report.isValid)
        #expect(report.warnings.isEmpty)
        let config = DistillationStudioConfig(
            features: PHOTONFeatureFlags(photonMode: .photon16x, jepaAlignmentEnabled: true, sparseCopyBankEnabled: true),
            colab: ColabDiLoCoConfig(accelerator: .g4)
        )
        let yaml1 = try graph.compileComposeV3YAML(name: "studio: test\n---", distillation: config)
        let yaml2 = try graph.compileComposeV3YAML(name: "studio: test\n---", distillation: config)
        #expect(yaml1 == yaml2)
        #expect(yaml1.hasPrefix("version: 3\n"))
        let spec = try ComposeFile.parse(yaml1, file: "studio.yaml")
        #expect(spec.version == 3 && !spec.hasPipeline && spec.issues.isEmpty)
        #expect(ComposeGraphValidator.validate(spec).isEmpty)
        let parsedGraph = try #require(spec.graphs["default"])
        #expect(parsedGraph.steps.map(\.id) == ["rag_lookup", "primary_llm", "safety_gate", "final_out"])
        #expect(parsedGraph.output == "final_out")
        #expect(parsedGraph.steps[1].needs == ["rag_lookup"])

        let noDistillYAML = try graph.compileComposeV3YAML(name: "plain-studio")
        let noDistillSpec = try ComposeFile.parse(noDistillYAML, file: "plain.yaml")
        #expect(noDistillSpec.issues.isEmpty && noDistillSpec.version == 3)

        let minimal = ComposeBlockGraph(
            nodes: [
                ComposeBlockNode(id: "m", kind: .model, label: "Model", modelOrRef: "repo/m"),
                ComposeBlockNode(id: "out", kind: .output, label: "Out", modelOrRef: "text"),
            ],
            edges: [ComposeBlockEdge(from: "m", to: "out")]
        )
        let minSpec = try ComposeFile.parse(try minimal.compileComposeV3YAML(name: "minimal"), file: "min.yaml")
        #expect(minSpec.issues.isEmpty && minSpec.graphs["default"]?.output == "out")

        let diamond = ComposeBlockGraph(
            nodes: [
                ComposeBlockNode(id: "m", kind: .model, label: "Model", modelOrRef: "repo/m"),
                ComposeBlockNode(id: "a_rag", kind: .rag, label: "RAG", modelOrRef: "semantic_cache"),
                ComposeBlockNode(id: "b_tool", kind: .tool, label: "Tool", modelOrRef: "status"),
                ComposeBlockNode(id: "r", kind: .router, label: "Route", modelOrRef: "repo/decider"),
                ComposeBlockNode(id: "g", kind: .guardrail, label: "Gate", modelOrRef: ""),
                ComposeBlockNode(id: "out", kind: .output, label: "Out", modelOrRef: "json"),
            ],
            edges: [
                ComposeBlockEdge(from: "m", to: "a_rag"),
                ComposeBlockEdge(from: "m", to: "b_tool"),
                ComposeBlockEdge(from: "m", to: "r"),
                ComposeBlockEdge(from: "r", to: "g"),
                ComposeBlockEdge(from: "a_rag", to: "out"),
                ComposeBlockEdge(from: "b_tool", to: "out"),
                ComposeBlockEdge(from: "g", to: "out", condition: "kind=code"),
            ]
        )
        let diamondSpec = try ComposeFile.parse(try diamond.compileComposeV3YAML(name: "diamond", distillation: config), file: "diamond.yaml")
        #expect(diamondSpec.issues.isEmpty && ComposeGraphValidator.validate(diamondSpec).isEmpty)
        #expect(diamondSpec.graphs["default"]?.steps.last?.needs == ["a_rag", "b_tool", "g"])
        #expect(diamondSpec.graphs["default"]?.steps.last?.out == .json)
        #expect(diamondSpec.graphs["default"]?.steps.last?.when?.decide == ["kind": "code"])
    }

    @Test("Compose v3 compiler rejects invalid, blank, and duplicate edge conditions")
    func composeV3RejectsInvalidAndDuplicateConditions() {
        let m = ComposeBlockNode(id: "m", kind: .model, label: "M", modelOrRef: "repo/m")
        let r = ComposeBlockNode(id: "r", kind: .router, label: "R", modelOrRef: "repo/decider")
        let out = ComposeBlockNode(id: "out", kind: .output, label: "Out", modelOrRef: "text")
        for bad in ["kind=", "bad key=x", "   ", "a\nb=c"] {
            let g = ComposeBlockGraph(nodes: [m, out], edges: [ComposeBlockEdge(from: "m", to: "out", condition: bad)])
            #expect(throws: ComposeBlockCompileError.self) { _ = try g.compileComposeV3YAML(name: "bad-cond") }
        }
        let dupExplicit = ComposeBlockGraph(nodes: [m, r, out], edges: [
            ComposeBlockEdge(from: "m", to: "out", condition: "kind=a"),
            ComposeBlockEdge(from: "r", to: "out", condition: "kind=b"),
        ])
        #expect(throws: ComposeBlockCompileError.self) { _ = try dupExplicit.compileComposeV3YAML(name: "dup-explicit") }
        let dupRoute = ComposeBlockGraph(nodes: [m, r, out], edges: [
            ComposeBlockEdge(from: "m", to: "out", condition: "fast"),
            ComposeBlockEdge(from: "r", to: "out", condition: "slow"),
        ])
        #expect(throws: ComposeBlockCompileError.self) { _ = try dupRoute.compileComposeV3YAML(name: "dup-route") }
    }

    @Test("Compose v3 compiler rejects invalid RAG, tool, cloud, and model-less output graphs")
    func composeV3CompilerRejectsInvalidReferences() throws {
        let graph = ComposeBlockGraph.starterTemplate
        let config = DistillationStudioConfig(
            features: PHOTONFeatureFlags(photonMode: .photon16x, jepaAlignmentEnabled: true, sparseCopyBankEnabled: true),
            colab: ColabDiLoCoConfig(accelerator: .g4)
        )
        let badRAG = ComposeBlockGraph(nodes: [
            ComposeBlockNode(id: "m", kind: .model, label: "M", modelOrRef: "repo/m"),
            ComposeBlockNode(id: "r", kind: .rag, label: "R", modelOrRef: "redis"),
        ])
        #expect(throws: ComposeBlockCompileError.self) { _ = try badRAG.compileComposeV3YAML(name: "bad-rag") }
        let badTool = ComposeBlockGraph(nodes: [
            ComposeBlockNode(id: "m", kind: .model, label: "M", modelOrRef: "repo/m"),
            ComposeBlockNode(id: "t", kind: .tool, label: "T", modelOrRef: "ext:tool"),
        ])
        #expect(throws: ComposeBlockCompileError.self) { _ = try badTool.compileComposeV3YAML(name: "bad-tool") }
        let badCloud = ComposeBlockGraph(nodes: [
            ComposeBlockNode(id: "m", kind: .model, label: "M", modelOrRef: "cloud:openrouter/x"),
        ])
        #expect(throws: ComposeBlockCompileError.self) { _ = try badCloud.compileComposeV3YAML(name: "bad-cloud") }
        let noModel = ComposeBlockGraph(nodes: [ComposeBlockNode(id: "out", kind: .output, label: "Out")])
        #expect(throws: ComposeBlockCompileError.missingModelNode) { _ = try noModel.compileComposeV3YAML(name: "no-model") }

        let payload = try graph.promoteToSimple(presetID: "fast-rag", displayName: "Fast RAG", distillation: config)
        #expect(payload.presetID == "fast-rag")
        #expect(payload.primaryModel == "mlx-community/gemma-4-12B-it-qat-4bit")
        #expect(payload.nodeCount == 4)
        #expect(payload.warnings.isEmpty)
    }
}

extension DistillationAndComposeStudio1597Tests {
    @Test("Promote to Simple fails closed when graph lacks an output node or distillation is invalid")
    func promoteFailsClosed() {
        let noOutput = ComposeBlockGraph(
            nodes: [ComposeBlockNode(id: "m", kind: .model, label: "Model", modelOrRef: "repo/m")]
        )
        #expect(throws: ComposeBlockCompileError.missingOutputNode) {
            try noOutput.promoteToSimple(presetID: "bad", displayName: "Bad")
        }

        let badDistill = DistillationStudioConfig(objective: DistillationObjective(onPolicyFraction: -0.5))
        #expect(throws: ComposeBlockCompileError.invalidDistillation(.invalidOnPolicyFraction(-0.5))) {
            try ComposeBlockGraph.starterTemplate.promoteToSimple(
                presetID: "bad",
                displayName: "Bad",
                distillation: badDistill
            )
        }
    }

    @Test("Reducer enforces Advanced and Pro capability gates via ModeCapabilityPolicy")
    func reducerEnforcesCapabilityPolicy() {
        var state = ComposeBlockBuilderState(mode: .simple)
        #expect(!state.canAccessStudio)
        let denied = ComposeBlockBuilderReducer.reduce(&state, .selectPHOTONMode(.photon16x))
        #expect(denied.isEmpty)
        #expect(state.distillation.features.photonMode == .photon4x)
        #expect(state.compileError == "studio.error.mode_required")

        _ = ComposeBlockBuilderReducer.reduce(&state, .setMode(.labs))
        #expect(!state.canAccessStudio)

        _ = ComposeBlockBuilderReducer.reduce(&state, .setMode(.advanced))
        #expect(state.canAccessStudio)
        #expect(!state.canEditRawYAML)
        let advEffects = ComposeBlockBuilderReducer.reduce(&state, .selectPHOTONMode(.photon16x))
        #expect(advEffects.isEmpty)
        #expect(state.distillation.features.photonMode == .photon16x)
        let rawDenied = ComposeBlockBuilderReducer.reduce(&state, .requestExportRawYAML)
        #expect(rawDenied.isEmpty)
        #expect(state.compileError == "studio.error.pro_required")

        _ = ComposeBlockBuilderReducer.reduce(&state, .setMode(.pro))
        #expect(state.canEditRawYAML)
        let proEffects = ComposeBlockBuilderReducer.reduce(&state, .requestExportRawYAML)
        #expect(proEffects.count == 1)
    }

    @Test("Reducer preserves prior valid distillation config on invalid updates and handles DAG edits cleanly")
    func reducerValidateBeforeMutateAndGraphTransitions() throws {
        var state = ComposeBlockBuilderState(mode: .pro)
        let priorWeights = state.distillation.objective.lossWeights
        _ = ComposeBlockBuilderReducer.reduce(&state, .updateLossWeights(kl: .nan, jsd: 0.2, srkl: 0.2))
        #expect(state.distillation.objective.lossWeights == priorWeights)
        #expect(state.distillationError == .nonFiniteWeight(.kl))

        _ = ComposeBlockBuilderReducer.reduce(&state, .updateLossWeights(kl: 0.4, jsd: 0.3, srkl: 0.3))
        #expect(state.distillationError == nil)
        #expect(state.distillation.objective.lossWeights.kl == 0.4)

        let overVRAM = DiLoCoRemoteStatus(usedVRAMGiB: 60, totalVRAMGiB: 80)
        _ = ComposeBlockBuilderReducer.reduce(&state, .updateRemoteStatus(overVRAM))
        _ = ComposeBlockBuilderReducer.reduce(&state, .selectAccelerator(.l4))
        #expect(state.distillation.colab.remoteStatus.totalVRAMGiB == 24)
        #expect(state.distillation.colab.remoteStatus.usedVRAMGiB == 24)

        _ = ComposeBlockBuilderReducer.reduce(&state, .updateNodePosition(id: "rag_lookup", x: .nan, y: 100))
        #expect(state.graph.nodes.first(where: { $0.id == "rag_lookup" })?.x == 90)

        let syncEffects = ComposeBlockBuilderReducer.reduce(&state, .requestColabSync)
        guard case .syncColabStatus(let syncedCfg, let syncGen) = try #require(syncEffects.first) else {
            Issue.record("Expected syncColabStatus effect")
            return
        }
        #expect(syncedCfg == state.distillation)
        _ = ComposeBlockBuilderReducer.reduce(&state, .updateTemperature(3.0))
        _ = ComposeBlockBuilderReducer.reduce(&state, .colabSyncSucceeded(DiLoCoRemoteStatus(phase: .completed), generation: syncGen))
        #expect(state.distillation.colab.remoteStatus.phase != .completed)

        let cycleEdge = ComposeBlockEdge(from: "final_out", to: "rag_lookup")
        _ = ComposeBlockBuilderReducer.reduce(&state, .addEdge(cycleEdge))
        #expect(!state.validationReport.isAcyclic)
        #expect(state.compiledYAML.isEmpty)

        _ = ComposeBlockBuilderReducer.reduce(&state, .removeEdge(id: cycleEdge.id))
        #expect(state.validationReport.isValid)
        #expect(state.compiledYAML.contains("version: 3"))

        let promoteEffects = ComposeBlockBuilderReducer.reduce(
            &state,
            .requestPromoteToSimple(presetID: "studio-v1", displayName: "Studio V1")
        )
        guard case .persistPromotedPreset(let promoted, let promoteGen) = try #require(promoteEffects.first) else {
            Issue.record("Expected persistPromotedPreset effect")
            return
        }
        #expect(state.promotedPreset == nil && state.lastStatusKey == "studio.status.promoting")
        _ = ComposeBlockBuilderReducer.reduce(&state, .promotionFailed(errorKey: "studio.error.promote_failed", generation: promoteGen))
        #expect(state.promotedPreset == nil && state.compileError == "studio.error.promote_failed")

        let retryPromote = ComposeBlockBuilderReducer.reduce(
            &state,
            .requestPromoteToSimple(presetID: "studio-v1", displayName: "Studio V1")
        )
        guard case .persistPromotedPreset(let retried, let retryGen) = try #require(retryPromote.first) else {
            Issue.record("Expected retried persistPromotedPreset effect")
            return
        }
        _ = ComposeBlockBuilderReducer.reduce(&state, .promotionSucceeded(retried, generation: retryGen))
        #expect(state.promotedPreset?.presetID == promoted.presetID && state.lastStatusKey == "studio.status.promoted")

        let exportEffects = ComposeBlockBuilderReducer.reduce(&state, .requestExportRawYAML)
        guard case .exportCompiledYAML(_, let exportGen) = try #require(exportEffects.first) else {
            Issue.record("Expected exportCompiledYAML effect")
            return
        }
        #expect(state.lastStatusKey == "studio.status.exporting")
        _ = ComposeBlockBuilderReducer.reduce(&state, .yamlExportFailed(errorKey: "studio.error.export_failed", generation: exportGen))
        #expect(state.compileError == "studio.error.export_failed" && state.lastStatusKey == nil)

        _ = ComposeBlockBuilderReducer.reduce(&state, .removeNode(id: "rag_lookup"))
        #expect(!state.graph.nodes.contains(where: { $0.id == "rag_lookup" }))
        #expect(!state.graph.edges.contains(where: { $0.from == "rag_lookup" || $0.to == "rag_lookup" }))
    }

    @Test("ComposeBlockBuilderReducer.handler dispatches explicit failure actions on backend errors")
    @MainActor
    func handlerSurfacesFailuresHonestly() async {
        struct Boom: Error {}
        let client = ComposeBlockBuilderClient(
            syncColab: { _ in throw Boom() },
            promotePreset: { _ in throw Boom() },
            exportYAML: { _ in throw Boom() }
        )
        let store = Store(
            ComposeBlockBuilderState(mode: .pro, remoteActionsAvailable: true),
            reduce: ComposeBlockBuilderReducer.reduce,
            handle: ComposeBlockBuilderReducer.handler(client: client)
        )
        store.send(.requestPromoteToSimple(presetID: "p1", displayName: "P1"))
        await store.settle()
        #expect(store.state.promotedPreset == nil)
        #expect(store.state.compileError == "studio.error.promote_failed")

        store.send(.requestExportRawYAML)
        await store.settle()
        #expect(store.state.compileError == "studio.error.export_failed")

        store.send(.requestColabSync)
        await store.settle()
        #expect(store.state.distillation.colab.remoteStatus.phase == .failed)
        #expect(store.state.compileError == "studio.colab.error.sync_failed")
    }
}

@Suite("Compose canvas placement (#1597)")
struct ComposeCanvasLayoutTests {
    @Test
    func staleTargetsCannotMutateTheGraph() {
        var state = ComposeBlockBuilderState(mode: .pro)
        let original = state.graph
        for edge in [
            ComposeBlockEdge(from: "final_out", to: "final_out"),
            ComposeBlockEdge(from: "final_out", to: "deleted"),
            ComposeBlockEdge(from: "deleted", to: "rag_lookup"),
            ComposeBlockEdge(from: "rag_lookup", to: "primary_llm"),
        ] {
            #expect(!state.canConnect(from: edge.from, to: edge.to))
            _ = ComposeBlockBuilderReducer.reduce(&state, .addEdge(edge))
            #expect(state.graph == original)
        }
        let fresh = ComposeBlockEdge(from: "rag_lookup", to: "final_out")
        _ = ComposeBlockBuilderReducer.reduce(&state, .addEdge(fresh))
        #expect(state.graph.edges.last == fresh)
        #expect(!state.canConnect(from: fresh.from, to: fresh.to))
    }

    @Test
    func rowsGrowAndReuseDeletedSlots() throws {
        var nodes = ComposeBlockGraph.starterTemplate.nodes
        for n in 4..<17 {
            let slot = ComposeCanvasLayout(nodes).next
            nodes.append(ComposeBlockNode(id: "extra\(n)", kind: .model, label: "M", x: slot.x, y: slot.y))
        }
        let layout = ComposeCanvasLayout(nodes)
        #expect(layout.height > 4 * 72)
        #expect(layout.centers.count == nodes.count)
        for (index, node) in nodes.enumerated() {
            let center = try #require(layout.centers[node.id])
            #expect((76...642).contains(center.x))
            #expect(center.y + 36 <= layout.height)
            for other in nodes.prefix(index) {
                let position = try #require(layout.centers[other.id])
                #expect(abs(center.x - position.x) >= 180 || abs(center.y - position.y) >= 72)
            }
        }
        let removed = nodes.remove(at: 6)
        #expect(ComposeCanvasLayout(nodes).next == layout.centers[removed.id])
        let sparse = ComposeCanvasLayout(Array(nodes.suffix(4)))
        #expect(Set(sparse.centers.values).count == 4)
        #expect(sparse.height == 256)
    }

    @Test
    func invalidCoordinatesNeverEnlargeCanvas() {
        let nodes = [Double.nan, .infinity, .greatestFiniteMagnitude].enumerated().map { index, value in
            ComposeBlockNode(id: "invalid\(index)", kind: .model, label: "M", x: value, y: value)
        }
        let layout = ComposeCanvasLayout(nodes)
        #expect(layout.height == 256)
        #expect(Set(layout.centers.values).count == nodes.count)
        #expect(layout.centers.values.allSatisfy { $0.x.isFinite && $0.y.isFinite })
    }
}
